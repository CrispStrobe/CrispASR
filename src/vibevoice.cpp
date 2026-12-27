// vibevoice.cpp — Microsoft VibeVoice-ASR runtime.
//
// Pipeline: 24kHz PCM → acoustic σ-VAE encoder → connector → Qwen2 LM → text
//           24kHz PCM → semantic encoder → connector ↗
//
// Two parallel CNN tokenizer encoders (ConvNeXt blocks with depthwise conv),
// projected to LM space via FC connectors, then autoregressive Qwen2 decoder.

// MSVC's <cmath>/<math.h> only exposes M_PI when this is defined BEFORE
// the very first include in the translation unit (any transitive
// #include <math.h> in vibevoice.h or the ggml headers commits the
// macro state — defining it later is a no-op). Linux/macOS get M_PI
// via libc compat; Windows CI fails with C2065 without this.
#define _USE_MATH_DEFINES

#include "vibevoice.h"
#include "vibevoice_backend_policy.h"
#include "core/gpu_layers.h"
#include "core/attention.h"
#include "core/bpe.h"
#include "core/cpu_byte_weights.h"
#include "core/cpu_convnext.h"
#include "core/vibevoice_draft.h"
#include "core/vibevoice_tts_tokenizer.h"
#include "core/vibevoice_tts_generation.h"
#include "core/vibevoice_asr_prompt.h"
#include "core/conv.h"
#include "core/ffn.h"
#include "core/sched_prof.h"
#include "core/gguf_loader.h"
#include "core/vibevoice_semantic_weights.h"
#include "core/gpu_backend_pref.h" // crispasr_init_gpu_backend (#214)
#include "core/crispasr_env.h"
#include "vibevoice_wav_ref.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>
#include "core/ggml_cpu_backend.h"

// ====================================================================
// Bench instrumentation — `VIBEVOICE_BENCH=1` for per-stage timings.
// ====================================================================

static bool vibevoice_bench_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = crispasr_env::get("CRISPASR_VIBEVOICE_BENCH");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

struct vibevoice_bench_stage {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit vibevoice_bench_stage(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~vibevoice_bench_stage() {
        if (!vibevoice_bench_enabled())
            return;
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::fprintf(stderr, "  vibevoice_bench: %-22s %.2f ms\n", name, ms);
    }
};

// ====================================================================
// Hyperparams
// ====================================================================

struct vibevoice_hparams {
    int d_lm = 1536;
    int n_lm_layers = 28;
    int n_heads = 12;
    int n_kv_heads = 2;
    int d_ffn = 8960;
    int vocab_size = 151936;
    int head_dim = 128;
    int context_length = 65536;
    float rope_theta = 1000000.0f;
    int vae_dim_acoustic = 64;
    int vae_dim_semantic = 128;
    int n_encoder_stages = 7;
    int n_filters = 32;
    int total_downsample = 3200;
    int has_decoder = 0;
    int tts_n_layers = 0; // Separate realtime TTS LM layers; base TTS also uses 0.
    bool asr_checkpoint = true;
    bool asr_streaming = false;
    int stream_chunk_frames = 22;
    int stream_lookahead_frames = 4;
    int stream_frame_samples = 3200;
    int stream_sample_rate = 24000;
    int stream_max_position_embeddings = 65536;
    bool stream_normalize_audio = true;
    int stream_text_chunk_end_id = 151665;
    int stream_speech_start_id = 151646;
    int stream_speech_end_id = 151647;
    std::vector<int> encoder_ratios;
    std::vector<int> encoder_depths;
};

// ====================================================================
// Model
// ====================================================================

struct vibevoice_model {
    vibevoice_hparams hp;
    std::map<std::string, ggml_tensor*> tensors;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_rank;

    // Lazily built greedy-tokenizer lookup over `vocab` (see
    // tokenize_text_greedy). Scoped to the model so a second model with a
    // different vocab is not tokenized with the first's (same single-model
    // assumption as the dequant caches fixed in PR #244).
    // mutable: tokenize_text_greedy takes `const vibevoice_model&`.
    mutable std::map<std::string, int> greedy_vocab_map;
    mutable int greedy_max_token_len = 0;
};

struct vibevoice_context {
    vibevoice_model model;
    vibevoice_context_params params;
    bool reference_wav_selected = false;
    std::string reference_wav;
    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    // PLAN #69a: optional second buffer for layers spilled to CPU.
    // Non-null only when CRISPASR_N_GPU_LAYERS triggered a split load.
    ggml_backend_buffer_t buf_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_context* weight_ctx = nullptr;
    // KV cache for LM decoder (positive path)
    ggml_context* kv_ctx = nullptr;
    ggml_backend_buffer_t kv_buf = nullptr;
    ggml_tensor* kv_k = nullptr;
    ggml_tensor* kv_v = nullptr;
    int kv_max_ctx = 0;
    int kv_n_used = 0;
    // ASR frequency penalty (session set_frequency_penalty, #610). 0 = off.
    float asr_frequency_penalty = 0.0f;
    // KV cache for TTS negative path (CFG)
    ggml_context* kv_neg_ctx = nullptr;
    ggml_backend_buffer_t kv_neg_buf = nullptr;
    ggml_tensor* kv_neg_k = nullptr;
    ggml_tensor* kv_neg_v = nullptr;
    // Voice prompt (pre-computed KV caches for speaker identity)
    struct voice_prompt {
        int lm_seq_len = 0;
        int tts_seq_len = 0;
        int neg_lm_seq_len = 0;
        int neg_tts_seq_len = 0;
        std::map<std::string, ggml_tensor*> tensors;
        ggml_context* ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
    } voice;
    std::vector<uint8_t> compute_meta;
    // Pre-permuted ConvTranspose1d weights for decomposed col2im path.
    std::vector<ggml_tensor*> dec_ups_w_perm;
    ggml_context* ctx_perm = nullptr;
    ggml_backend_buffer_t buf_perm = nullptr;
    vibevoice_semantic_weights::Copies semantic_ffn_weights;
    // CPU: copies with 8 bits per weight of the F16 prediction head, which runs at every diffusion step.
    core_cpu_byte_weights::Weights byte_weights;
    // Cached prediction head graph (reused across DPM steps)
    ggml_context* pred_graph_ctx = nullptr;
    ggml_cgraph* pred_graph = nullptr;
    int pred_graph_n_frames = 0;
    std::vector<uint8_t> pred_graph_meta;
    // Dedicated scheduler for the cached pred-head graph. A cached graph's
    // tensors keep the buffer pointers assigned by the LAST alloc on its
    // scheduler; if any OTHER graph on the same scheduler forces the
    // gallocr to grow (free + realloc its compute buffer), those pointers
    // dangle and the next sched_alloc_graph of the cached graph reads a
    // freed ggml_backend_buffer in split_graph (issue #171 CPU segfault,
    // ASan heap-use-after-free). A private sched only ever sees this one
    // fixed-topology graph, so its gallocr never reallocates under it.
    ggml_backend_sched_t pred_sched = nullptr;

    // Persistent 1-token embedding micro-graph (perf-sweep TODO-5): the AR
    // loops call run_token_embedding_lookup once PER TOKEN; a fresh graph +
    // sched_reset + sched_alloc per call is pure lifecycle overhead for a
    // single get_rows. Own gallocr pinned to the backend where tok_emb
    // actually lives (same placement the sched would pick), fully independent
    // of the shared sched — same isolation rationale as pred_sched above.
    struct {
        std::vector<uint8_t> meta;
        ggml_context* ctx0 = nullptr;
        ggml_cgraph* gf = nullptr;
        ggml_tensor* ids = nullptr;
        ggml_tensor* out = nullptr;
        ggml_gallocr_t ga = nullptr;
        ggml_backend_t be = nullptr;
        bool disabled = false; // init failed once — stay on the legacy path
    } embed1;
    // §201 Lk-bucketed TTS LM step graphs (positive + negative KV paths)
    struct LmBucket {
        int lk = 0;
        ggml_context* ctx = nullptr;
        std::vector<uint8_t> meta;
        ggml_cgraph* gf = nullptr;
    };
    static constexpr int kLmNBuckets = 4;
    static constexpr int kLmBucketLks[kLmNBuckets] = {128, 256, 512, 1024};
    std::array<LmBucket, kLmNBuckets> lm_buckets_pos{};
    std::array<LmBucket, kLmNBuckets> lm_buckets_neg{};
    // One scheduler per KV path (0=positive, 1=negative). The CFG loop
    // alternates positive/negative LM steps every frame; if both cached
    // bucket graphs shared one scheduler, each alternation with different
    // bucket sizes would realloc the gallocr and dangle the other graph's
    // buffer pointers (same use-after-free class as pred_sched above —
    // this is what "CUDA illegal memory access" in issue #184 was).
    ggml_backend_sched_t lm_step_sched[2] = {nullptr, nullptr};
    // Bucket index of the graph most recently allocated on each scheduler.
    // Only that graph's buffer pointers are valid; switching buckets must
    // rebuild the incoming graph (see run_lm_step).
    int lm_active_bucket_pos = -1;
    int lm_active_bucket_neg = -1;
    // Graph schedulers and the persistent one-token embedding graph are shared
    // by all calls on this loaded model. Serialize compute while allowing each
    // streaming session to retain its own KV storage between calls.
    std::mutex compute_mutex;
};

// ====================================================================
// Defaults
// ====================================================================

extern "C" struct vibevoice_context_params vibevoice_context_default_params(void) {
    vibevoice_context_params p;
    p.n_threads = 4;
    p.max_new_tokens = 0;
    p.verbosity = 1;
    p.use_gpu = true;
    p.tts_steps = 20;
    p.seed = 0;
    p.cfg_scale = 0.0f;
    p.flash_attn = true;
    return p;
}

extern "C" int vibevoice_resolve_max_new_tokens(int configured, int n_samples) {
    if (configured > 0)
        return configured;
    const int audio_seconds = std::max(0, (int)(((int64_t)n_samples + 24000 - 1) / 24000));
    return std::max(512, audio_seconds * 8);
}

// ====================================================================
// Init
// ====================================================================

extern "C" struct vibevoice_context* vibevoice_init_from_file(const char* path_model,
                                                              struct vibevoice_context_params params) {
    auto* ctx = new vibevoice_context();
    ctx->params = params;
    auto& m = ctx->model;
    auto& hp = m.hp;

    gguf_context* gctx = core_gguf::open_metadata(path_model);
    if (!gctx) {
        delete ctx;
        return nullptr;
    }

    hp.d_lm = core_gguf::kv_u32(gctx, "vibevoice.d_lm", 1536);
    hp.n_lm_layers = core_gguf::kv_u32(gctx, "vibevoice.n_lm_layers", 28);
    hp.n_heads = core_gguf::kv_u32(gctx, "vibevoice.n_heads", 12);
    hp.n_kv_heads = core_gguf::kv_u32(gctx, "vibevoice.n_kv_heads", 2);
    hp.d_ffn = core_gguf::kv_u32(gctx, "vibevoice.d_ffn", 8960);
    hp.vocab_size = core_gguf::kv_u32(gctx, "vibevoice.vocab_size", 151936);
    hp.head_dim = core_gguf::kv_u32(gctx, "vibevoice.head_dim", 128);
    // Legacy base GGUFs omit the decoder context. Source configs use 64K
    // for 1.5B and 32K for 7B (hidden_size=3584).
    hp.context_length =
        core_gguf::kv_u32(gctx, "vibevoice.context_length", core_vibevoice_tts::legacy_context_length(hp.d_lm));
    hp.rope_theta = core_gguf::kv_f32(gctx, "vibevoice.rope_theta", 1000000.0f);
    hp.vae_dim_acoustic = core_gguf::kv_u32(gctx, "vibevoice.vae_dim_acoustic", 64);
    hp.vae_dim_semantic = core_gguf::kv_u32(gctx, "vibevoice.vae_dim_semantic", 128);
    hp.n_encoder_stages = core_gguf::kv_u32(gctx, "vibevoice.n_encoder_stages", 7);
    hp.n_filters = core_gguf::kv_u32(gctx, "vibevoice.n_filters", 32);
    hp.total_downsample = core_gguf::kv_u32(gctx, "vibevoice.total_downsample", 3200);
    hp.has_decoder = core_gguf::kv_u32(gctx, "vibevoice.has_decoder", 0);
    hp.tts_n_layers = core_gguf::kv_u32(gctx, "vibevoice.tts_n_layers", 0);
    // Older base TTS converts were incorrectly labeled vibevoice-asr (#589).
    // New converts preserve the source checkpoint's trained task explicitly;
    // legacy synthesis tensors are checked by vibevoice_has_asr below.
    hp.asr_checkpoint = core_gguf::kv_u32(gctx, "vibevoice.supports_asr", 1) != 0 &&
                        core_gguf::kv_str(gctx, "general.architecture", "") != "vibevoice-tts";
    hp.asr_streaming = core_gguf::kv_u32(gctx, "vibevoice.asr_streaming", 0) != 0;
    hp.stream_chunk_frames = core_gguf::kv_u32(gctx, "vibevoice.streaming.chunk_frames", 22);
    hp.stream_lookahead_frames = core_gguf::kv_u32(gctx, "vibevoice.streaming.lookahead_frames", 4);
    hp.stream_frame_samples = core_gguf::kv_u32(gctx, "vibevoice.streaming.frame_samples", hp.total_downsample);
    hp.stream_sample_rate = core_gguf::kv_u32(gctx, "vibevoice.streaming.sample_rate", 24000);
    hp.stream_max_position_embeddings = core_gguf::kv_u32(gctx, "vibevoice.streaming.max_position_embeddings", 65536);
    hp.stream_normalize_audio = core_gguf::kv_u32(gctx, "vibevoice.streaming.normalize_audio", 1) != 0;
    hp.stream_text_chunk_end_id = core_gguf::kv_u32(gctx, "vibevoice.streaming.text_chunk_end_id", 151665);
    hp.stream_speech_start_id = core_gguf::kv_u32(gctx, "vibevoice.streaming.speech_start_id", 151646);
    hp.stream_speech_end_id = core_gguf::kv_u32(gctx, "vibevoice.streaming.speech_end_id", 151647);

    // Read encoder arrays
    int ratios_key = gguf_find_key(gctx, "vibevoice.encoder_ratios");
    if (ratios_key >= 0) {
        int n = gguf_get_arr_n(gctx, ratios_key);
        hp.encoder_ratios.resize(n);
        for (int i = 0; i < n; i++)
            hp.encoder_ratios[i] = ((const int32_t*)gguf_get_arr_data(gctx, ratios_key))[i];
    }
    int depths_key = gguf_find_key(gctx, "vibevoice.encoder_depths");
    if (depths_key >= 0) {
        int n = gguf_get_arr_n(gctx, depths_key);
        hp.encoder_depths.resize(n);
        for (int i = 0; i < n; i++)
            hp.encoder_depths[i] = ((const int32_t*)gguf_get_arr_data(gctx, depths_key))[i];
    }

    // Load vocabulary
    const int tok_key = gguf_find_key(gctx, "tokenizer.ggml.tokens");
    if (tok_key >= 0) {
        int n = gguf_get_arr_n(gctx, tok_key);
        m.vocab.resize(n);
        m.token_to_id.reserve((size_t)n);
        for (int i = 0; i < n; i++) {
            const char* s = gguf_get_arr_str(gctx, tok_key, i);
            if (s) {
                m.vocab[i] = s;
                m.token_to_id[m.vocab[i]] = (int32_t)i;
            }
        }
    }
    const int merges_key = gguf_find_key(gctx, "tokenizer.ggml.merges");
    if (merges_key >= 0) {
        int n = gguf_get_arr_n(gctx, merges_key);
        m.merge_rank.reserve((size_t)n);
        for (int i = 0; i < n; i++) {
            const char* s = gguf_get_arr_str(gctx, merges_key, i);
            if (s)
                m.merge_rank[s] = (int32_t)i;
        }
    }

    // #418 (second finding): BitNet ternary weights (TQ1_0/TQ2_0) cannot be
    // used from a Vulkan buffer — no Vulkan kernels exist for the type, so the
    // scheduler aborts at the first lookup: "pre-allocated tensor
    // (lm.tok_emb.weight) in a buffer (Vulkan0) that cannot run the operation"
    // (ggml-backend.cpp:940). Scan the tensor types while the metadata is
    // still open so backend selection below can route the whole model to CPU
    // instead of aborting. CRISPASR_VIBEVOICE_TQ_VULKAN=1 keeps Vulkan anyway
    // (bisection gate for when Vulkan gains TQ kernels).
    bool has_tq_weights = false;
    for (int64_t ti = 0, tn = gguf_get_n_tensors(gctx); ti < tn; ti++) {
        const ggml_type tt = gguf_get_tensor_type(gctx, ti);
        if (tt == GGML_TYPE_TQ1_0 || tt == GGML_TYPE_TQ2_0) {
            has_tq_weights = true;
            break;
        }
    }

    gguf_free(gctx);

    if (params.verbosity >= 1) {
        fprintf(stderr, "vibevoice: d_lm=%d, layers=%d, heads=%d/%d, ffn=%d, vocab=%d\n", hp.d_lm, hp.n_lm_layers,
                hp.n_heads, hp.n_kv_heads, hp.d_ffn, hp.vocab_size);
        fprintf(stderr, "vibevoice: vae_acoustic=%d, vae_semantic=%d, downsample=%dx\n", hp.vae_dim_acoustic,
                hp.vae_dim_semantic, hp.total_downsample);
    }

    // Backend selection: GPU first, CPU fallback. The scheduler requires
    // a CPU backend to be present as the final backend when the primary
    // backend is Metal/CUDA/Vulkan.
    ctx->backend = hp.d_lm > 0 ? (params.use_gpu ? crispasr_init_gpu_backend(params.n_threads)
                                                 : core_cpu_backend::init(params.n_threads))
                               : core_cpu_backend::init();
    if (has_tq_weights && ctx->backend) {
        const char* bname = ggml_backend_name(ctx->backend);
        const char* keep = crispasr_env::get("CRISPASR_VIBEVOICE_TQ_VULKAN");
        if (bname && std::strncmp(bname, "Vulkan", 6) == 0 && !(keep && keep[0] == '1')) {
            fprintf(stderr, "vibevoice: BitNet (TQ) weights have no Vulkan kernels — running this model on "
                            "CPU instead (issue #418; override with CRISPASR_VIBEVOICE_TQ_VULKAN=1)\n");
            ggml_backend_free(ctx->backend);
            ctx->backend = nullptr; // fall through to the CPU path below
        }
    }
    if (!ctx->backend)
        ctx->backend = core_cpu_backend::init();
    ctx->backend_cpu = core_cpu_backend::init();
    if (ctx->backend_cpu)
        core_cpu_backend::set_n_threads(ctx->backend_cpu, params.n_threads > 0 ? params.n_threads : 4);
    ctx->backend = core_cpu_backend::gpu_or_cpu(ctx->backend, ctx->backend_cpu);
    if (!ctx->backend) {
        delete ctx;
        return nullptr;
    }

    // PLAN #69a: when CRISPASR_N_GPU_LAYERS is set and < the active LM
    // layer count, route the heavy LM layers above N onto the CPU
    // backend. Vibevoice has two modes — ASR-only (lm.layers.<N>.*,
    // n_lm_layers) and TTS (tts_lm.layers.<N>.*, tts_n_layers); we pick
    // the mode-appropriate prefix and threshold so the dominant decode
    // path is what gets split. The light base-LM layers in TTS mode
    // (4 layers used only for base-hidden splicing) stay on GPU.
    core_gguf::WeightLoad wl;
    // Session n_gpu_layers, else CRISPASR_N_GPU_LAYERS (#610).
    const int n_gpu_layers_env = core_gpu_layers::resolve();
    const bool tts_mode = hp.tts_n_layers > 0;
    const char* split_prefix = tts_mode ? "tts_lm.layers." : "lm.layers.";
    const int total_layers = tts_mode ? hp.tts_n_layers : hp.n_lm_layers;
    const bool do_split = ctx->backend_cpu && ctx->backend_cpu != ctx->backend && n_gpu_layers_env >= 0 &&
                          n_gpu_layers_env < total_layers;
    if (do_split) {
        core_gguf::LayerSplitConfig cfg{split_prefix, n_gpu_layers_env};
        if (!core_gguf::load_weights_split(path_model, ctx->backend, ctx->backend_cpu,
                                           core_gguf::is_gpu_tensor_with_prefix, &cfg, "vibevoice", wl)) {
            ggml_backend_free(ctx->backend);
            delete ctx;
            return nullptr;
        }
        fprintf(stderr, "vibevoice: layer offload (%s): gpu=[0,%d), cpu=[%d,%d) (CRISPASR_N_GPU_LAYERS=%d)\n",
                split_prefix, n_gpu_layers_env, n_gpu_layers_env, total_layers, n_gpu_layers_env);
    } else {
        // TTS on a CPU: the language models in ggml's packed layout. ASR files are several times as large and stay mapped.
        std::vector<std::string> packed;
        if (hp.has_decoder && core_cpu_backend::is_cpu(ctx->backend))
            packed = {"lm.layers.", "tts_lm.layers."};
        if (!core_gguf::load_weights_repack(path_model, ctx->backend, packed, "vibevoice", wl,
                                            /*prefer_amx=*/true)) {
            ggml_backend_free(ctx->backend);
            delete ctx;
            return nullptr;
        }
    }
    ctx->weight_ctx = wl.ctx;
    ctx->buf = wl.buf;
    ctx->buf_cpu = wl.buf_cpu;
    m.tensors = wl.tensors;

    if (hp.has_decoder && core_cpu_backend::is_cpu(ctx->backend))
        for (const auto& [name, w] : m.tensors)
            if (name.compare(0, 12, "pred.layers.") == 0)
                ctx->byte_weights.add(w, params.n_threads);

    // Same-weight/PCM replay isolates semantic drift to activation rounding in
    // quantized FFN matmul. F16 recovery is opt-in for base TTS until full-model
    // GPU quality/memory checks pass (the 1.5B encoder needs ~576 MiB of copies).
    const char* recover_semantic = crispasr_env::get("CRISPASR_VIBEVOICE_SEMANTIC_F16");
    const bool base_tts = hp.has_decoder && hp.tts_n_layers == 0 && !hp.asr_streaming && !vibevoice_has_asr(ctx);
    if (base_tts && recover_semantic && recover_semantic[0] == '1' &&
        !vibevoice_semantic_weights::recover(m.tensors, ctx->backend, ctx->semantic_ffn_weights)) {
        fprintf(stderr, "vibevoice: semantic FFN weight recovery failed\n");
        vibevoice_free(ctx);
        return nullptr;
    }

    // VibeVoice decoder upsampling is ConvTranspose1d. The decomposed
    // mul_mat + col2im path has stable backend behavior across CPU/GPU.
    if (hp.has_decoder && !hp.encoder_ratios.empty()) {
        const int n_stages = (int)hp.encoder_ratios.size();
        std::vector<ggml_tensor*> srcs(n_stages);
        std::vector<ggml_tensor**> dsts(n_stages);
        ctx->dec_ups_w_perm.resize(n_stages, nullptr);
        for (int i = 0; i < n_stages; i++) {
            char wn[128];
            snprintf(wn, sizeof(wn), "at_dec.us.%d.0.convtr.weight", i + 1);
            auto it = m.tensors.find(wn);
            srcs[i] = (it != m.tensors.end()) ? it->second : nullptr;
            dsts[i] = &ctx->dec_ups_w_perm[i];
        }
        core_convt::permute_convt1d_weights_batch(srcs.data(), dsts.data(), n_stages, ctx->backend, &ctx->ctx_perm,
                                                  &ctx->buf_perm);
    }

    {
        int n_be = 0;
        ggml_backend_t backends[2];
        backends[n_be++] = ctx->backend;
        if (ctx->backend_cpu && ctx->backend_cpu != ctx->backend)
            backends[n_be++] = ctx->backend_cpu;
        ctx->sched = ggml_backend_sched_new(backends, nullptr, n_be, 65536, false, false);
    }
    ctx->compute_meta.resize(ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(65536, false));

    if (params.verbosity >= 1) {
        const char* be_name = ggml_backend_name(ctx->backend);
        fprintf(stderr, "vibevoice: loaded %zu tensors (backend: %s)\n", m.tensors.size(), be_name);
    }

    return ctx;
}

// ====================================================================
// Free
// ====================================================================

// Runtime setter for the DPM-Solver++ step count. The synth path
// reads ctx->params.tts_steps inside vibevoice_synthesize on every
// call, so post-init mutation just changes the next call's
// schedule resolution.
extern "C" void vibevoice_set_tts_steps(struct vibevoice_context* ctx, int steps) {
    if (!ctx)
        return;
    if (steps < 4)
        steps = 4;
    if (steps > 100)
        steps = 100;
    ctx->params.tts_steps = steps;
}

extern "C" void vibevoice_set_frequency_penalty(struct vibevoice_context* ctx, float penalty) {
    if (ctx)
        ctx->asr_frequency_penalty = penalty > 0.0f ? penalty : 0.0f;
}

extern "C" void vibevoice_set_max_new_tokens(struct vibevoice_context* ctx, int n) {
    if (ctx)
        ctx->params.max_new_tokens = n > 0 ? n : 0;
}

extern "C" void vibevoice_set_seed(struct vibevoice_context* ctx, uint32_t seed) {
    if (ctx)
        ctx->params.seed = seed;
}

extern "C" void vibevoice_set_cfg_scale(struct vibevoice_context* ctx, float scale) {
    if (ctx)
        ctx->params.cfg_scale = scale > 0.0f ? scale : 0.0f;
}

extern "C" void vibevoice_set_reference_wav(struct vibevoice_context* ctx, const char* path) {
    if (!ctx)
        return;
    ctx->reference_wav_selected = path != nullptr;
    ctx->reference_wav = path ? path : "";
}

extern "C" void vibevoice_free(struct vibevoice_context* ctx) {
    if (!ctx)
        return;
    if (ctx->embed1.ga)
        ggml_gallocr_free(ctx->embed1.ga);
    if (ctx->embed1.ctx0)
        ggml_free(ctx->embed1.ctx0);
    if (ctx->pred_graph_ctx)
        ggml_free(ctx->pred_graph_ctx);
    for (auto& bk : ctx->lm_buckets_pos)
        if (bk.ctx)
            ggml_free(bk.ctx);
    for (auto& bk : ctx->lm_buckets_neg)
        if (bk.ctx)
            ggml_free(bk.ctx);
    for (int i = 0; i < 2; i++)
        if (ctx->lm_step_sched[i])
            ggml_backend_sched_free(ctx->lm_step_sched[i]);
    if (ctx->pred_sched)
        ggml_backend_sched_free(ctx->pred_sched);
    if (ctx->kv_neg_buf)
        ggml_backend_buffer_free(ctx->kv_neg_buf);
    if (ctx->kv_neg_ctx)
        ggml_free(ctx->kv_neg_ctx);
    if (ctx->kv_buf)
        ggml_backend_buffer_free(ctx->kv_buf);
    if (ctx->kv_ctx)
        ggml_free(ctx->kv_ctx);
    if (ctx->sched)
        ggml_backend_sched_free(ctx->sched);
    ctx->semantic_ffn_weights.clear();
    if (ctx->buf_perm)
        ggml_backend_buffer_free(ctx->buf_perm);
    if (ctx->ctx_perm)
        ggml_free(ctx->ctx_perm);
    if (ctx->voice.buf)
        core_gguf::release_weight_buffer(ctx->voice.buf);
    if (ctx->voice.ctx)
        ggml_free(ctx->voice.ctx);
    if (ctx->buf)
        core_gguf::release_weight_buffer(ctx->buf);
    if (ctx->buf_cpu)
        core_gguf::release_weight_buffer(ctx->buf_cpu);
    if (ctx->weight_ctx)
        ggml_free(ctx->weight_ctx);
    if (ctx->backend_cpu && ctx->backend_cpu != ctx->backend)
        ggml_backend_free(ctx->backend_cpu);
    // Free the primary backend last — buffers above were allocated against it,
    // and on Metal an unreleased backend leaves the residency set live and
    // trips ggml_metal_rsets_free's assert at process exit.
    if (ctx->backend)
        ggml_backend_free(ctx->backend);
    delete ctx;
}

// ====================================================================
// ggml graph helpers
// ====================================================================

// Per-synthesis codec state. Only convolution input tails survive graph calls;
// neither the graph nor its activation storage grows with generated duration.
struct vibevoice_codec_stream {
    struct edge {
        std::vector<float> values;
        ggml_tensor* input = nullptr;
        ggml_tensor* output = nullptr;
    };
    std::map<std::string, edge> edges;

    ggml_tensor* prepend(ggml_context* g, ggml_tensor* x, ggml_tensor* weight, int history, bool initial_zeros = true) {
        if (history == 0)
            return x;
        const std::string key = ggml_get_name(weight);
        auto found = edges.find(key);
        const bool first = found == edges.end();
        auto& e = edges[key];
        if (first && initial_zeros)
            e.values.resize((size_t)x->ne[0] * history, 0.0f);
        auto* joined = x;
        e.input = nullptr;
        if (!e.values.empty()) {
            e.input = ggml_new_tensor_2d(g, GGML_TYPE_F32, x->ne[0], e.values.size() / x->ne[0]);
            ggml_set_input(e.input);
            joined = ggml_concat(g, e.input, x, 1);
        }
        const int retained = std::min<int64_t>(history, joined->ne[1]);
        e.output = ggml_cont(g, ggml_view_2d(g, joined, joined->ne[0], retained, joined->nb[1],
                                             (joined->ne[1] - retained) * joined->nb[1]));
        ggml_set_output(e.output);
        return joined;
    }

    void expand(ggml_cgraph* gf) {
        for (auto& kv : edges)
            ggml_build_forward_expand(gf, kv.second.output);
    }
    void set_inputs() {
        for (auto& kv : edges) {
            auto& e = kv.second;
            if (e.input)
                ggml_backend_tensor_set(e.input, e.values.data(), 0, e.values.size() * sizeof(float));
        }
    }
    void capture() {
        for (auto& kv : edges) {
            auto& e = kv.second;
            e.values.resize(ggml_nelements(e.output));
            ggml_backend_tensor_get(e.output, e.values.data(), 0, e.values.size() * sizeof(float));
        }
    }
};

// ConvRMSNorm: operates on [C, T] (ne[0]=C), normalizes over C per time step
static ggml_tensor* build_conv_rms_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, float eps = 1e-5f) {
    // x: [C, T], w: [C]. ggml_rms_norm normalizes over ne[0]=C. Good.
    // ggml_mul(x, w): x=[C,T], w=[C]. w broadcasts over T. OK.
    x = ggml_rms_norm(ctx, x, eps);
    if (w) {
        // Verify shapes match before mul
        if (x->ne[0] != w->ne[0]) {
            fprintf(stderr, "  BUG: conv_rms_norm shape mismatch: x=[%lld,%lld] w=[%lld]\n", (long long)x->ne[0],
                    (long long)x->ne[1], (long long)w->ne[0]);
        }
        x = ggml_mul(ctx, x, w);
    }
    return x;
}

// Causal Conv1d: zero-pad left by (K-1)*dilation - (stride-1), then conv1d.
// Uses zero (constant) padding — config pad_mode='constant'.
// Input/output in [C, T] format (channels-first, like PyTorch).
//
// Uses ggml_conv_1d (with transpose) — this works on ALL backends including
// Metal/CUDA/Vulkan via im2col. The conv_1d_cf direct kernel is CPU-only
// and saves ~2 transposes per call, but im2col+transpose is fast on GPU.
static ggml_tensor* build_causal_conv1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int stride,
                                        vibevoice_codec_stream* stream = nullptr) {
    int K = (int)w->ne[0];
    int dilation = 1;
    int pad_left = (K - 1) * dilation - (stride - 1); // VibeVoice/EnCodec convention
    if (pad_left < 0)
        pad_left = 0;
    if (stream) {
        x = stream->prepend(ctx, x, w, pad_left);
        pad_left = 0;
    }
    // x is [C, T], transpose to [T, C] for ggml_conv_1d
    x = ggml_cont(ctx, ggml_transpose(ctx, x)); // [T, C]
    int T_in = (int)x->ne[0];
    // Compute extra right padding for stride alignment
    int pad_right = 0;
    if (!stream && stride > 1) {
        double n_frames = (double)(T_in - K + pad_left) / stride + 1.0;
        int ideal_length = ((int)ceil(n_frames) - 1) * stride + (K - pad_left);
        pad_right = ideal_length - T_in;
        if (pad_right < 0)
            pad_right = 0;
    }
    if (pad_left > 0 || pad_right > 0)
        x = ggml_pad_ext(ctx, x, pad_left, pad_right, 0, 0, 0, 0, 0, 0);
    x = ggml_conv_1d(ctx, w, x, stride, 0, dilation);
    // conv_1d output: [T_out, C_out] → transpose to [C_out, T_out]
    if (b) {
        ggml_tensor* xt = ggml_cont(ctx, ggml_transpose(ctx, x)); // [C_out, T_out]
        xt = ggml_add(ctx, xt, b);
        return xt;
    }
    return ggml_cont(ctx, ggml_transpose(ctx, x));
}

// Causal depthwise Conv1d using ggml_conv_1d_dw (im2col, works on ALL backends).
// Input/output in [C, T] format.
// Uses transpose + ggml_conv_1d_dw + transpose to stay GPU-compatible.
static ggml_tensor* build_causal_dw_conv1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b,
                                           vibevoice_codec_stream* stream = nullptr) {
    if (!w)
        return x; // weight missing — model may not contain this encoder; return input unchanged
    int K = (int)w->ne[0];
    int pad_left = K - 1;

    if (stream) {
        x = stream->prepend(ctx, x, w, pad_left);
        pad_left = 0;
    }
    // Transpose [C, T] → [T, C] for ggml_conv_1d_dw
    x = ggml_cont(ctx, ggml_transpose(ctx, x));
    if (pad_left > 0)
        x = ggml_pad_ext(ctx, x, pad_left, 0, 0, 0, 0, 0, 0, 0);
    x = ggml_conv_1d_dw(ctx, w, x, 1, 0, 1);
    // conv_1d_dw returns 3D+ → flatten then transpose back to [C, T]
    if (ggml_n_dims(x) > 2)
        x = ggml_reshape_2d(ctx, x, x->ne[0], x->ne[1] * x->ne[2]);
    x = ggml_cont(ctx, ggml_transpose(ctx, x));
    if (b)
        x = ggml_add(ctx, x, b); // [C] + [C, T] broadcasts
    return x;
}

// Block1D: ConvNeXt block
//   mixer: ConvRMSNorm → depthwise_conv → gamma_scale → residual
//   FFN:   ConvRMSNorm → linear1(SiLU)→linear2 → gamma_scale → residual
static ggml_tensor* build_block1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* norm_w, ggml_tensor* dw_conv_w,
                                  ggml_tensor* dw_conv_b, ggml_tensor* gamma, ggml_tensor* ffn_norm_w,
                                  ggml_tensor* ffn_up_w, ggml_tensor* ffn_up_b, ggml_tensor* ffn_down_w,
                                  ggml_tensor* ffn_down_b, ggml_tensor* ffn_gamma,
                                  vibevoice_codec_stream* stream = nullptr, bool cpu_ops = false) {
    // Mixer path
    ggml_tensor* residual = x;
    ggml_tensor* h = build_conv_rms_norm(ctx, x, norm_w);
    if (cpu_ops && core_cpu_convnext::dw_conv_supported(dw_conv_w, dw_conv_b))
        h = core_cpu_convnext::causal_dw_conv(ctx, h, dw_conv_w, dw_conv_b);
    else
        h = build_causal_dw_conv1d(ctx, h, dw_conv_w, dw_conv_b, stream);
    if (gamma) {
        if (h->ne[0] != gamma->ne[0])
            fprintf(stderr, "  BUG: gamma shape mismatch: h=[%lld,%lld] gamma=[%lld]\n", (long long)h->ne[0],
                    (long long)h->ne[1], (long long)gamma->ne[0]);
        h = ggml_mul(ctx, h, gamma);
    }
    x = ggml_add(ctx, residual, h);

    // FFN path: h is [C, T] (ne[0]=C). mul_mat operates on ne[0].
    // linear: mul_mat(w=[C_in, C_out], h=[C_in, T]) → [C_out, T]
    //
    // Official VibeVoice σ-VAE FFN (modular_vibevoice_tokenizer.py:591-608):
    //     linear1 → GELU → linear2
    // We previously used SiLU here — auditorily this manifested as "crackly"
    // distortion in the decoded audio: latents matched cos≥0.999 vs the official
    // model but the reconstructed waveform amplitude was ~65% of reference and
    // per-frame audio cos was 0.7-0.9.
    residual = x;
    h = build_conv_rms_norm(ctx, x, ffn_norm_w);
    h = ggml_mul_mat(ctx, ffn_up_w, h); // [C, C_ffn] @ [C, T] → [C_ffn, T]
    if (ffn_up_b)
        h = ggml_add(ctx, h, ffn_up_b);
    // GELU, per upstream: vibevoice/modular/modular_vibevoice_tokenizer.py, class
    // FFN — `self.gelu = ACT2FN["gelu"]`, applied between linear1 and linear2.
    //
    // Do not "fix" this to SiLU. Our own reference dumper
    // (tools/reference_backends/vibevoice.py::_block1d) used F.silu, so a
    // per-layer diff blamed every ConvNeXt stage and swapping this to silu
    // raised speech_features parity 0.83 -> 0.98 against that dumper — while
    // turning a correct Korean transcript into fluent Vietnamese. The parity
    // number was measuring agreement with our own mistake; the transcript was
    // measuring the truth. The dumper was fixed instead.
    // GELU_ERF, not ggml_gelu: transformers' ACT2FN["gelu"] is GELUActivation,
    // i.e. the exact erf form, while ggml_gelu is the tanh approximation.
    // 0xShug0/audio.cpp independently picks GeluApproximation::ExactErf in the
    // same block. The two differ by up to 4.1e-4 per element, which compounds
    // through 26 ConvNeXt blocks. CRISPASR_VIBEVOICE_GELU_TANH=1 restores the
    // approximation for A/B; gelu_erf is implemented on CPU, Metal, CUDA and
    // Vulkan, so this costs no portability.
    static const bool gelu_tanh = [] {
        const char* v = getenv("CRISPASR_VIBEVOICE_GELU_TANH");
        return v && v[0] == '1';
    }();
    h = gelu_tanh ? ggml_gelu(ctx, h) : cpu_ops ? core_cpu_convnext::gelu_erf(ctx, h) : ggml_gelu_erf(ctx, h);
    h = ggml_mul_mat(ctx, ffn_down_w, h); // [C_ffn, C] @ [C_ffn, T] → [C, T]
    if (ffn_down_b)
        h = ggml_add(ctx, h, ffn_down_b);
    if (ffn_gamma)
        h = ggml_mul(ctx, h, ffn_gamma); // [C] * [C, T]
    x = ggml_add(ctx, residual, h);

    return x;
}

// ====================================================================
// Build tokenizer encoder graph
// ====================================================================

// Build ggml graph for one σ-VAE tokenizer encoder (acoustic or semantic).
// prefix: "at_enc" for acoustic, "st_enc" for semantic
// Input: [1, T] mono audio → Output: [vae_dim, T_out] mean
// Defined below; used by the per-layer encoder taps.
static void vibevoice_dump_f32(const char* dir, const char* name, const float* data, size_t n);

static bool vibevoice_enc_should_use_cpu(vibevoice_context* ctx);

// The core/cpu_convnext.h ops, for an encoder graph that runs on the CPU.
// CRISPASR_VIBEVOICE_ENC_CPU_OPS=0 keeps the ggml ops.
static bool vibevoice_enc_cpu_ops(vibevoice_context* ctx) {
    const char* e = crispasr_env::get("CRISPASR_VIBEVOICE_ENC_CPU_OPS");
    if (e && strcmp(e, "0") == 0)
        return false;
    return core_cpu_backend::is_cpu(ctx->backend) || vibevoice_enc_should_use_cpu(ctx);
}

static ggml_cgraph* build_tokenizer_encoder_graph(vibevoice_context* ctx, const char* prefix, int n_samples,
                                                  vibevoice_codec_stream* stream = nullptr,
                                                  ggml_context** graph_context = nullptr) {
    auto& hp = ctx->model.hp;
    auto& ts = ctx->model.tensors;

    auto G = [&](const std::string& name) -> ggml_tensor* {
        auto it = ts.find(name);
        return it != ts.end() ? it->second : nullptr;
    };
    std::string pfx(prefix);

    size_t mem = ctx->compute_meta.size();
    ggml_init_params ip = {mem, ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    const ggml_context_ptr ctx0_owner(graph_context ? nullptr : ctx0);
    if (graph_context)
        *graph_context = ctx0;
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 65536, false);

    // Input: channels-first [C=1, T=n_samples]
    // In ggml: ne[0]=1 (channel), ne[1]=n_samples (time)
    // But our conv functions expect [C, T] and internally transpose to [T, C]
    // So store as [C=1, T=n_samples] → ne[0]=1, ne[1]=n_samples
    ggml_tensor* inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_samples);
    ggml_set_name(inp, "audio_in");
    ggml_set_input(inp);

    ggml_tensor* h = inp;

    // Opt-in: mark every per-layer intermediate as a graph output so it can be
    // read back. Off by default — marking outputs blocks buffer reuse and costs
    // memory, which is exactly why the values are otherwise clobbered.
    const bool dump_layers = crispasr_env::get("CRISPASR_VIBEVOICE_DUMP_DIR") != nullptr;

    // Downsample layers + stages
    // ratios are REVERSED in the encoder: config [8,5,5,4,2,2] → encoder [2,2,4,5,5,8]
    std::vector<int> ratios(hp.encoder_ratios.rbegin(), hp.encoder_ratios.rend());
    const bool cpu_ops = !stream && vibevoice_enc_cpu_ops(ctx);

    for (int si = 0; si < hp.n_encoder_stages; si++) {
        // Downsample
        char wn[128], bn[128];
        snprintf(wn, sizeof(wn), "%s.ds.%d.0.conv.weight", prefix, si);
        snprintf(bn, sizeof(bn), "%s.ds.%d.0.conv.bias", prefix, si);
        ggml_tensor* ds_w = G(wn);
        ggml_tensor* ds_b = G(bn);
        if (ds_w) {
            int stride = (si == 0) ? 1 : ratios[si - 1]; // stem has stride 1
            h = build_causal_conv1d(ctx0, h, ds_w, ds_b, stride, stream);
        }
        // Per-layer taps for localising an encoder divergence (#369): the
        // stage API bottoms out at the encoder OUTPUT, so a cos 0.83 there says
        // nothing about which of the 7 downsample layers or their blocks caused
        // it. set_output is mandatory, not decoration — without it ggml reuses
        // the buffer and a later layer overwrites what you meant to read.
        if (dump_layers) {
            char dn[64];
            snprintf(dn, sizeof(dn), "enc_ds_%d", si);
            ggml_set_name(h, dn);
            ggml_set_output(h);
            ggml_build_forward_expand(gf, h);
        }

        // Stage blocks
        int n_blocks = (si < (int)hp.encoder_depths.size()) ? hp.encoder_depths[si] : 3;
        for (int bi = 0; bi < n_blocks; bi++) {
            char base[128];
            snprintf(base, sizeof(base), "%s.s.%d.%d", prefix, si, bi);

            h = build_block1d(ctx0, h, G(std::string(base) + ".norm.weight"), G(std::string(base) + ".dw_conv.weight"),
                              G(std::string(base) + ".dw_conv.bias"), G(std::string(base) + ".gamma"),
                              G(std::string(base) + ".ffn_ln.weight"), G(std::string(base) + ".ffn.up.weight"),
                              G(std::string(base) + ".ffn.up.bias"), G(std::string(base) + ".ffn.down.weight"),
                              G(std::string(base) + ".ffn.down.bias"), G(std::string(base) + ".ffn_gamma"), stream,
                              cpu_ops);
        }
        if (dump_layers) {
            char sn[64];
            snprintf(sn, sizeof(sn), "enc_stage_%d", si);
            ggml_set_name(h, sn);
            ggml_set_output(h);
            ggml_build_forward_expand(gf, h);
        }
    }

    // Final norm
    // Check for final norm tensor (at_enc has norm disabled based on config)
    // Actually config says disable_last_norm=true, so norm is Identity
    // But let's check if there's a norm tensor
    {
        char nn[128];
        snprintf(nn, sizeof(nn), "%s.norm.weight", prefix);
        ggml_tensor* norm_w = G(nn);
        if (norm_w)
            h = build_conv_rms_norm(ctx0, h, norm_w);
    }

    // Head conv: Conv1d(last_dim → vae_dim, K=7)
    {
        char wn[128], bn[128];
        snprintf(wn, sizeof(wn), "%s.head.weight", prefix);
        snprintf(bn, sizeof(bn), "%s.head.bias", prefix);
        ggml_tensor* head_w = G(wn);
        ggml_tensor* head_b = G(bn);
        if (head_w)
            h = build_causal_conv1d(ctx0, h, head_w, head_b, 1, stream);
    }

    ggml_set_name(h, "encoder_out");
    ggml_set_output(h);
    ggml_build_forward_expand(gf, h);
    if (stream)
        stream->expand(gf);
    return gf;
}

// ====================================================================
// Stage helpers (shared by public stage API and vibevoice_transcribe)
// ====================================================================

// Cap per-chunk raw audio length fed to the encoder in one graph-build-
// and-compute call. ggml's CUDA unary-op kernels (e.g. GELU,
// ggml/src/ggml-cuda/unary.cu) take the element count as a 32-bit `int`.
// The encoder's stage-0 FFN GELU runs on a [C_ffn=128, T] tensor with
// stride 1 (T = n_samples, not yet downsampled), so INT32_MAX/128 ≈ 698.9s
// @ 24kHz overflows the CUDA kernel launch ("invalid argument"). 300s is
// comfortably under that, with ~2.3x margin for any other similarly-shaped
// op, and needs only ~12 chunks for a full 60-minute recording.
// Override: CRISPASR_VIBEVOICE_ENCODER_CHUNK_SECONDS (default 300; on a GPU the
// window halves down to 30 s when the encoder graph does not fit, #610).
static constexpr int VIBEVOICE_ENCODER_MAX_CHUNK_SAMPLES_DEFAULT = 300 * 24000;

// Left-context audio prepended to every chunk after the first, in samples.
// The encoder is causal-only (build_causal_conv1d/build_causal_dw_conv1d
// both left-pad only), so a hard cut at a chunk boundary would otherwise
// feed the first several output frames zero history instead of real
// preceding audio. 10s is a generous bound on the encoder's true receptive
// field summed across all 7 ConvNeXt stages.
// Override: CRISPASR_VIBEVOICE_ENCODER_CONTEXT_SECONDS (default 10).
static constexpr int VIBEVOICE_ENCODER_LEFT_CONTEXT_SAMPLES_DEFAULT = 10 * 24000;

// Smallest window the out-of-memory retry in run_encoder_stage halves down to.
static constexpr int VIBEVOICE_ENCODER_MIN_CHUNK_SAMPLES = 30 * 24000;

// `explicit_out` reports whether the user set the window, which disables the
// out-of-memory retry (the user asked for exactly this window).
static int vibevoice_encoder_max_chunk_samples(bool* explicit_out = nullptr) {
    const char* v = getenv("CRISPASR_VIBEVOICE_ENCODER_CHUNK_SECONDS");
    if (v && v[0]) {
        int s = atoi(v);
        if (s > 0) {
            if (explicit_out)
                *explicit_out = true;
            return s * 24000;
        }
    }
    if (explicit_out)
        *explicit_out = false;
    return VIBEVOICE_ENCODER_MAX_CHUNK_SAMPLES_DEFAULT;
}

static int vibevoice_encoder_left_context_samples() {
    const char* v = getenv("CRISPASR_VIBEVOICE_ENCODER_CONTEXT_SECONDS");
    if (v && v[0]) {
        int s = atoi(v);
        if (s > 0)
            return s * 24000;
    }
    return VIBEVOICE_ENCODER_LEFT_CONTEXT_SAMPLES_DEFAULT;
}

// Run one tokenizer encoder call: a single graph build + compute, no
// chunking. Returns [vae_dim * T] row-major, frame-first.
// Issue #418: whether the σ-VAE tokenizer encoders (at_enc / st_enc) run on
// CPU instead of the active backend. On Vulkan devices whose
// maxComputeWorkGroupCount is 65535 (Intel Arc/Iris/UHD, llvmpipe) the
// encoder conv dispatches over long raw audio exceed the limit and ggml
// aborts in ggml_vk_dispatch_pipeline — the ASR-side twin of the decoder's
// issue-#52 fallback. Decision table in vibevoice_backend_policy.h; override
// with CRISPASR_VIBEVOICE_ENC_BACKEND={auto|cpu|gpu}.
static bool vibevoice_enc_should_use_cpu(vibevoice_context* ctx) {
    if (!ctx->backend_cpu || ctx->backend_cpu == ctx->backend)
        return false; // no distinct CPU backend wired — nothing to divert to
    const char* backend_name = ctx->backend ? ggml_backend_name(ctx->backend) : nullptr;
    const char* device_name = nullptr;
    if (ctx->backend) {
        ggml_backend_dev_t dev = ggml_backend_get_device(ctx->backend);
        // NOTE: dev_name for Vulkan is the registry label ("Vulkan0"); the
        // marketing string that carries "Intel"/"llvmpipe" is the DESCRIPTION.
        device_name = dev ? ggml_backend_dev_description(dev) : nullptr;
    }
    const bool cpu =
        vibevoice_policy::enc_use_cpu(crispasr_env::get("CRISPASR_VIBEVOICE_ENC_BACKEND"), backend_name, device_name);
    static bool s_logged = false;
    if (cpu && !s_logged) {
        s_logged = true;
        fprintf(stderr,
                "vibevoice: tokenizer encoders → CPU (device '%s' has a low Vulkan workgroup-count "
                "limit, issue #418; override with CRISPASR_VIBEVOICE_ENC_BACKEND=gpu)\n",
                device_name ? device_name : "?");
    }
    return cpu;
}

static std::vector<float> run_encoder_stage_one_call(vibevoice_context* ctx, const char* prefix, const float* samples,
                                                     int n_samples, int* out_T, int* out_vae_dim) {
    ggml_cgraph* gf = build_tokenizer_encoder_graph(ctx, prefix, n_samples);
    ggml_backend_sched_reset(ctx->sched);
    // #418: pin the whole encoder graph to CPU on low-workgroup-limit Vulkan
    // devices — same mechanism as the σ-VAE decoder's #52 fallback.
    if (vibevoice_enc_should_use_cpu(ctx)) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++)
            ggml_backend_sched_set_tensor_backend(ctx->sched, ggml_graph_node(gf, i), ctx->backend_cpu);
    }
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        fprintf(stderr, "vibevoice: %s graph alloc failed\n", prefix);
        return {};
    }
    ggml_tensor* inp = ggml_graph_get_tensor(gf, "audio_in");
    ggml_backend_tensor_set(inp, samples, 0, n_samples * sizeof(float));
    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "vibevoice: %s compute failed\n", prefix);
        return {};
    }
    // Write the per-layer taps (see the dump_layers note in the graph builder).
    // Prefixed by encoder so at_enc and st_enc do not overwrite each other.
    if (const char* dd = crispasr_env::get("CRISPASR_VIBEVOICE_DUMP_DIR")) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor* t = ggml_graph_node(gf, i);
            const char* nm = ggml_get_name(t);
            if (!nm || (strncmp(nm, "enc_ds_", 7) != 0 && strncmp(nm, "enc_stage_", 10) != 0))
                continue;
            const size_t n = ggml_nelements(t);
            std::vector<float> buf(n);
            ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(float));
            char full[160];
            snprintf(full, sizeof(full), "%s_%s", prefix, nm);
            vibevoice_dump_f32(dd, full, buf.data(), n);
        }
    }
    ggml_tensor* out = ggml_graph_get_tensor(gf, "encoder_out");
    int vae_dim = (int)out->ne[0];
    int T = (int)out->ne[1];
    std::vector<float> mean((size_t)vae_dim * T);
    ggml_backend_tensor_get(out, mean.data(), 0, (size_t)vae_dim * T * sizeof(float));
    if (out_T)
        *out_T = T;
    if (out_vae_dim)
        *out_vae_dim = vae_dim;
    return mean;
}

// Run one tokenizer encoder ("at_enc" acoustic or "st_enc" semantic) over
// arbitrarily long raw audio. Returns [vae_dim * T] row-major, frame-first
// — same contract as before chunking was added, so every caller (the
// exported vibevoice_run_acoustic_encoder/vibevoice_run_semantic_encoder/
// vibevoice_encode_speech stage API, vibevoice_transcribe_impl, and the TTS
// voice-cloning reference-encode path) gets the fix for free.
//
// Splits audio longer than VIBEVOICE_ENCODER_MAX_CHUNK_SAMPLES into chunks
// to avoid the CUDA int32 overflow above, using overlap-and-discard: each
// chunk after the first is extended with VIBEVOICE_ENCODER_LEFT_CONTEXT_SAMPLES
// of real preceding audio so the causal convs see true history, then the
// frames covering that extension are discarded before stitching. The
// discard count is measured empirically — by running the encoder on the
// left-context prefix alone and counting its output frames — rather than
// computed analytically, since build_causal_conv1d's stride-alignment
// right-padding makes an exact closed-form frame count fragile to derive
// across all 7 stages.
// Upstream normalises the waveform to -25 dBFS RMS before the sigma-VAE
// encoders (VibeVoice's documented default; the reference dump's `audio_norm`
// stage measures exactly 10^(-25/20) = 0.0562 RMS). We had the helper —
// vibevoice_normalize_ref_pcm in vibevoice_wav_ref.h, commented "matches
// Microsoft's default" — but its ONLY call site was the TTS voice-cloning path.
// ASR transcription fed the encoders whatever level the recording happened to
// have.
//
// A sigma-VAE encoder is not scale-invariant, so that is not cosmetic. Measured
// against upstream on a 6 s Korean clip: identical waveform (cos 0.9995) at
// -21.9 dBFS instead of -25.0, and speech_features came out at cos 0.82.
//
// It also makes transcription LEVEL-DEPENDENT, which matches the field report
// in #369: six takes of one sentence by one speaker spanning -20.9 to -26.0
// dBFS, some transcribing correctly and some losing the language entirely.
//
// Normalising here covers all three ASR entry points (run_acoustic_encoder,
// run_semantic_encoder, encode_speech) at one place. The TTS path normalises
// before it gets here, and RMS normalisation is idempotent, so it is unaffected.
// Disable with CRISPASR_VIBEVOICE_NO_INPUT_NORM=1 to compare against the old
// behaviour.
static std::vector<float> run_encoder_stage_window(vibevoice_context* ctx, const char* prefix, const float* samples,
                                                   int n_samples, int max_chunk, int* out_T, int* out_vae_dim);

static std::vector<float> run_encoder_stage(vibevoice_context* ctx, const char* prefix, const float* samples,
                                            int n_samples, int* out_T, int* out_vae_dim) {
    std::vector<float> normalized;
    static const bool s_no_norm = []() {
        const char* e = std::getenv("CRISPASR_VIBEVOICE_NO_INPUT_NORM");
        return e && e[0] == '1';
    }();
    if (!s_no_norm && ctx->model.hp.stream_normalize_audio && n_samples > 0) {
        normalized.assign(samples, samples + n_samples);
        vibevoice_normalize_ref_pcm(normalized);
        samples = normalized.data();
    }
    if (std::strcmp(prefix, "at_enc") == 0) {
        if (const char* dir = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_DUMP"))
            vibevoice_dump_f32(dir, "tts_voice_encoder_input", samples, n_samples);
    }
    // #610: the default 300 s window needs ~8 GB of encoder activations on a
    // GPU, so a long call on a 12 GB card failed outright. When the graph
    // cannot be allocated, retry with half the window down to 30 s. The
    // encoder is causal and every window after the first carries 10 s of
    // left context, so a smaller window yields the same features.
    bool window_explicit = false;
    int max_chunk = vibevoice_encoder_max_chunk_samples(&window_explicit);
    const bool can_shrink = !window_explicit && ctx->backend && ctx->backend != ctx->backend_cpu;
    while (true) {
        std::vector<float> res =
            run_encoder_stage_window(ctx, prefix, samples, n_samples, max_chunk, out_T, out_vae_dim);
        if (!res.empty() || !can_shrink || max_chunk <= VIBEVOICE_ENCODER_MIN_CHUNK_SAMPLES ||
            n_samples <= VIBEVOICE_ENCODER_MIN_CHUNK_SAMPLES)
            return res;
        max_chunk = std::max(VIBEVOICE_ENCODER_MIN_CHUNK_SAMPLES, std::min(max_chunk, n_samples) / 2);
        fprintf(stderr,
                "vibevoice: %s: encoder failed (likely out of GPU memory); retrying with a %d s window "
                "(CRISPASR_VIBEVOICE_ENCODER_CHUNK_SECONDS sets it)\n",
                prefix, max_chunk / 24000);
    }
}

static std::vector<float> run_encoder_stage_window(vibevoice_context* ctx, const char* prefix, const float* samples,
                                                   int n_samples, int max_chunk, int* out_T, int* out_vae_dim) {
    const int left_ctx = vibevoice_encoder_left_context_samples();
    const int n_chunks = (n_samples + max_chunk - 1) / max_chunk;
    if (n_chunks <= 1)
        return run_encoder_stage_one_call(ctx, prefix, samples, n_samples, out_T, out_vae_dim);

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "vibevoice: %s: audio %.1fs exceeds %ds encoder chunk limit, splitting into %d chunks\n",
                prefix, n_samples / 24000.0f, max_chunk / 24000, n_chunks);

    // Measure discard_T once: the left-context length is constant for all
    // chunks after the first, so encoding the prefix once gives us the
    // frame count to discard for every subsequent chunk — no need to
    // re-run the encoder on the prefix per chunk.
    int discard_T = 0;
    if (left_ctx > 0) {
        // Use the actual context length that chunk 1 will see (may be
        // clamped if chunk_start < left_ctx, but for chunk 1 with
        // chunk_start = max_chunk that's always the full left_ctx).
        const int ctx_len = std::min(left_ctx, max_chunk);
        int prefix_vae_dim = 0;
        auto prefix_mean = run_encoder_stage_one_call(ctx, prefix, samples, ctx_len, &discard_T, &prefix_vae_dim);
        if (prefix_mean.empty()) {
            fprintf(stderr, "vibevoice: %s: left-context measurement failed\n", prefix);
            return {};
        }
        if (ctx->params.verbosity >= 1)
            fprintf(stderr, "vibevoice: %s: left-context %ds → %d encoder frames to discard per chunk\n", prefix,
                    ctx_len / 24000, discard_T);
    }

    std::vector<float> out_mean;
    int total_T = 0;
    int vae_dim = 0;
    for (int c = 0; c < n_chunks; c++) {
        const int chunk_start = c * max_chunk;
        const int chunk_end = std::min(n_samples, chunk_start + max_chunk);
        const int raw_start = (c == 0) ? 0 : std::max(0, chunk_start - left_ctx);
        const int cur_discard = (c == 0) ? 0 : discard_T;

        int chunk_T = 0, chunk_vae_dim = 0;
        auto chunk_mean = run_encoder_stage_one_call(ctx, prefix, samples + raw_start, chunk_end - raw_start, &chunk_T,
                                                     &chunk_vae_dim);
        if (chunk_mean.empty()) {
            fprintf(stderr, "vibevoice: %s: encoder failed on chunk %d/%d\n", prefix, c + 1, n_chunks);
            return {};
        }
        vae_dim = chunk_vae_dim;
        const int skip = std::min(cur_discard, chunk_T); // defensive clamp
        out_mean.insert(out_mean.end(), chunk_mean.begin() + (size_t)skip * chunk_vae_dim, chunk_mean.end());
        total_T += chunk_T - skip;
    }
    if (out_T)
        *out_T = total_T;
    if (out_vae_dim)
        *out_vae_dim = vae_dim;
    return out_mean;
}

// Run one SpeechConnector (FC1 → RMSNorm → FC2) via ggml graph.
// Works with any weight dtype (F32, F16, Q4_K, …) — the backend handles dequantization.
// encoder_mean: row-major [T * vae_dim] (frame-first, dim-second). Returns [T * d_lm].
static std::vector<float> run_connector_stage(vibevoice_context* ctx, const char* prefix, const float* encoder_mean,
                                              int T, int vae_dim) {
    auto& m = ctx->model;
    auto& hp = m.hp;
    auto G = [&](const std::string& name) -> ggml_tensor* {
        auto it = m.tensors.find(name);
        return it != m.tensors.end() ? it->second : nullptr;
    };
    const int d_lm = hp.d_lm;
    ggml_tensor* fc1_w = G(std::string(prefix) + ".fc1.weight");
    ggml_tensor* fc1_b = G(std::string(prefix) + ".fc1.bias");
    ggml_tensor* norm_w = G(std::string(prefix) + ".norm.weight");
    ggml_tensor* fc2_w = G(std::string(prefix) + ".fc2.weight");
    ggml_tensor* fc2_b = G(std::string(prefix) + ".fc2.bias");

    if (!fc1_w || !fc2_w) {
        fprintf(stderr, "run_connector_stage: missing weights for prefix '%s'\n", prefix);
        return {};
    }

    // Build a small ggml graph: inp[vae_dim, T] → FC1 → RMSNorm → FC2 → out[d_lm, T]
    // Input layout: encoder_mean[t*vae_dim + k] corresponds to ne[0]=vae_dim, ne[1]=T.
    size_t mem = ctx->compute_meta.size();
    ggml_init_params ip = {mem, ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 4096, false);

    ggml_tensor* inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, vae_dim, T);
    ggml_set_name(inp, "conn_inp");
    ggml_set_input(inp);

    ggml_tensor* h = ggml_mul_mat(ctx0, fc1_w, inp); // [d_lm, T]
    if (fc1_b)
        h = ggml_add(ctx0, h, fc1_b);
    h = ggml_rms_norm(ctx0, h, 1e-6f);
    if (norm_w)
        h = ggml_mul(ctx0, h, norm_w);
    h = ggml_mul_mat(ctx0, fc2_w, h); // [d_lm, T]
    if (fc2_b)
        h = ggml_add(ctx0, h, fc2_b);

    ggml_set_name(h, "conn_out");
    ggml_set_output(h);
    ggml_build_forward_expand(gf, h);

    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        fprintf(stderr, "run_connector_stage: %s graph alloc failed\n", prefix);
        ggml_free(ctx0);
        return {};
    }

    // encoder_mean is row-major [T, vae_dim] → ggml [vae_dim, T] layout matches exactly
    ggml_backend_tensor_set(inp, encoder_mean, 0, (size_t)T * vae_dim * sizeof(float));

    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "run_connector_stage: %s compute failed\n", prefix);
        ggml_free(ctx0);
        return {};
    }

    ggml_tensor* out = ggml_graph_get_tensor(gf, "conn_out");
    std::vector<float> output((size_t)T * d_lm);
    ggml_backend_tensor_get(out, output.data(), 0, (size_t)T * d_lm * sizeof(float));
    ggml_free(ctx0);
    return output;
}

// Token embedding lookup via ggml_get_rows so quantized embedding tables
// (Q4_K, etc.) work correctly.
static std::vector<float> run_token_embedding_lookup(vibevoice_context* ctx, const int32_t* ids, int n_ids) {
    if (!ctx || !ids || n_ids <= 0)
        return {};

    auto& m = ctx->model;
    auto it = m.tensors.find("lm.tok_emb.weight");
    if (it == m.tensors.end() || !it->second)
        return {};

    // Persistent 1-token fast path (perf-sweep TODO-5). Byte-identical: the
    // same ggml_get_rows on the same weight, computed on the backend the
    // weight lives on (which is where the sched placed it in the legacy
    // path). VIBEVOICE_PERSIST_EMBED=0 restores the per-call graph.
    const bool persist_gate = [] {
        const char* e = std::getenv("VIBEVOICE_PERSIST_EMBED");
        return !(e && *e && *e == '0');
    }();
    if (n_ids == 1 && persist_gate && !ctx->embed1.disabled) {
        auto& e1 = ctx->embed1;
        if (!e1.ctx0) {
            // Pin to the weight's backend: host-resident weight + GPU main
            // backend would otherwise hit the no-auto-copy sched rule.
            e1.be = (it->second->buffer && ggml_backend_buffer_is_host(it->second->buffer) &&
                     !core_cpu_backend::is_cpu(ctx->backend))
                        ? ctx->backend_cpu
                        : ctx->backend;
            size_t mem1 = 16 * ggml_tensor_overhead() + ggml_graph_overhead();
            e1.meta.resize(mem1);
            ggml_init_params ip1 = {mem1, e1.meta.data(), true};
            e1.ctx0 = ggml_init(ip1);
            e1.ids = ggml_new_tensor_1d(e1.ctx0, GGML_TYPE_I32, 1);
            ggml_set_name(e1.ids, "tok_ids1");
            ggml_set_input(e1.ids);
            e1.out = ggml_get_rows(e1.ctx0, it->second, e1.ids);
            ggml_set_name(e1.out, "tok_emb1_out");
            ggml_set_output(e1.out);
            e1.gf = ggml_new_graph(e1.ctx0);
            ggml_build_forward_expand(e1.gf, e1.out);
            e1.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(e1.be));
            if (!e1.ga || !ggml_gallocr_alloc_graph(e1.ga, e1.gf)) {
                if (e1.ga)
                    ggml_gallocr_free(e1.ga);
                ggml_free(e1.ctx0);
                e1.ctx0 = nullptr;
                e1.ga = nullptr;
                e1.disabled = true;
            } else if (ctx->params.verbosity >= 1) {
                fprintf(stderr, "vibevoice: persistent embed micro-graph active (%s)\n", ggml_backend_name(e1.be));
            }
        }
        if (e1.ctx0) {
            // Re-set the input EVERY compute (gallocr aliasing gotcha).
            ggml_backend_tensor_set(e1.ids, ids, 0, sizeof(int32_t));
            if (ggml_backend_graph_compute(e1.be, e1.gf) == GGML_STATUS_SUCCESS) {
                std::vector<float> embeds((size_t)ctx->model.hp.d_lm);
                ggml_backend_tensor_get(e1.out, embeds.data(), 0, embeds.size() * sizeof(float));
                return embeds;
            }
            e1.disabled = true; // compute failed — legacy path from here on
        }
    }

    size_t mem = ctx->compute_meta.size();
    ggml_init_params ip = {mem, ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 4096, false);

    ggml_tensor* inp = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_ids);
    ggml_set_name(inp, "tok_ids");
    ggml_set_input(inp);

    ggml_tensor* out = ggml_get_rows(ctx0, it->second, inp); // [d_lm, n_ids]
    ggml_set_name(out, "tok_emb_out");
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        ggml_free(ctx0);
        return {};
    }

    ggml_backend_tensor_set(inp, ids, 0, (size_t)n_ids * sizeof(int32_t));
    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx0);
        return {};
    }

    std::vector<float> embeds((size_t)n_ids * ctx->model.hp.d_lm);
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "tok_emb_out"), embeds.data(), 0, embeds.size() * sizeof(float));
    ggml_free(ctx0);
    return embeds;
}

// Thin alias — delegates to core_bpe::token_bytes_to_utf8() (§175 DRY).
static std::string decode_qwen_piece(const std::string& s) {
    return core_bpe::token_bytes_to_utf8(s);
}

static void vibevoice_dump_i32(const char* dir, const char* name, const int32_t* data, size_t n) {
    if (!dir || !dir[0] || !name || !data || n == 0)
        return;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE* f = fopen(path, "wb");
    if (!f)
        return;
    fwrite(data, sizeof(int32_t), n, f);
    fclose(f);
}

static void vibevoice_dump_f32(const char* dir, const char* name, const float* data, size_t n) {
    if (!dir || !dir[0] || !name || !data || n == 0)
        return;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE* f = fopen(path, "wb");
    if (!f)
        return;
    fwrite(data, sizeof(float), n, f);
    fclose(f);
}

static bool vibevoice_load_f32_file(const char* path, std::vector<float>& out) {
    FILE* f = fopen(path, "rb");
    if (!f)
        return false;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return false;
    }
    long n_bytes = ftell(f);
    if (n_bytes < 0 || (n_bytes % (long)sizeof(float)) != 0) {
        fclose(f);
        return false;
    }
    rewind(f);
    out.resize((size_t)n_bytes / sizeof(float));
    bool ok = out.empty() || fread(out.data(), sizeof(float), out.size(), f) == out.size();
    fclose(f);
    return ok;
}

// ====================================================================
// Public stage API
// ====================================================================

extern "C" float* vibevoice_run_acoustic_encoder(struct vibevoice_context* ctx, const float* samples, int n_samples,
                                                 int* n_frames, int* vae_dim) {
    if (!ctx || !samples || n_samples <= 0)
        return nullptr;
    int T = 0, d = 0;
    auto v = run_encoder_stage(ctx, "at_enc", samples, n_samples, &T, &d);
    if (v.empty())
        return nullptr;
    if (n_frames)
        *n_frames = T;
    if (vae_dim)
        *vae_dim = d;
    float* out = (float*)malloc(v.size() * sizeof(float));
    memcpy(out, v.data(), v.size() * sizeof(float));
    return out;
}

extern "C" float* vibevoice_run_semantic_encoder(struct vibevoice_context* ctx, const float* samples, int n_samples,
                                                 int* n_frames, int* vae_dim) {
    if (!ctx || !samples || n_samples <= 0)
        return nullptr;
    int T = 0, d = 0;
    auto v = run_encoder_stage(ctx, "st_enc", samples, n_samples, &T, &d);
    if (v.empty())
        return nullptr;
    if (n_frames)
        *n_frames = T;
    if (vae_dim)
        *vae_dim = d;
    float* out = (float*)malloc(v.size() * sizeof(float));
    memcpy(out, v.data(), v.size() * sizeof(float));
    return out;
}

extern "C" float* vibevoice_run_connector(struct vibevoice_context* ctx, const char* prefix, const float* encoder_mean,
                                          int n_frames, int vae_dim, int* d_lm) {
    if (!ctx || !encoder_mean || n_frames <= 0)
        return nullptr;
    auto v = run_connector_stage(ctx, prefix, encoder_mean, n_frames, vae_dim);
    if (v.empty())
        return nullptr;
    if (d_lm)
        *d_lm = ctx->model.hp.d_lm;
    float* out = (float*)malloc(v.size() * sizeof(float));
    memcpy(out, v.data(), v.size() * sizeof(float));
    return out;
}

// ── BitNet activation quantization (#369) ───────────────────────────────────
//
// TQ2_0 gives us BitNet's WEIGHTS; it is a ternary container, not BitNet's
// inference. b1.58's forward has two halves and we only ever implemented one:
//
//     weights      s = 1/mean(|w|); round(w*s).clamp(-1,1)/s      <- the converter
//     activations  s = 127/max(|x|) PER TOKEN; round(x*s).clamp/s <- was missing
//
// The model was TRAINED with quantized activations, so feeding it unquantized
// ones is a divergence rather than an improvement — the same shape of mistake as
// handing a sigma-VAE its mean instead of a sample.
//
// ⚠ CPU-ONLY, and opt-in for that reason. ggml has no row-wise absmax, so this
// goes through ggml_map_custom1, which no GPU backend implements — enabling it
// on a GPU build drags those nodes onto the CPU. It exists to MEASURE whether
// the missing half matters (CRISPASR_VIBEVOICE_BITNET_ACT_QUANT=1). If it does,
// the answer is real kernels in the ggml fork, not this.
//
// The reference returns the DEQUANTIZED value (divided back by the scale), so
// this is a pure element-wise rounding of x and needs no custom matmul.
static void vibevoice_bitnet_act_quant_cb(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* ud) {
    (void)ud;
    const int64_t ne0 = a->ne[0]; // features of one token
    const int64_t nrows = ggml_nrows(a);
    for (int64_t r = ith; r < nrows; r += nth) {
        const float* src = (const float*)((const char*)a->data + r * a->nb[1]);
        float* out = (float*)((char*)dst->data + r * dst->nb[1]);
        float amax = 0.0f;
        for (int64_t i = 0; i < ne0; i++) {
            const float v = fabsf(src[i]);
            if (v > amax)
                amax = v;
        }
        if (amax < 1e-5f) // clamp_(min=1e-5), as the reference does
            amax = 1e-5f;
        const float scale = 127.0f / amax;
        for (int64_t i = 0; i < ne0; i++) {
            float q = roundf(src[i] * scale);
            if (q > 127.0f)
                q = 127.0f;
            if (q < -128.0f)
                q = -128.0f;
            out[i] = q / scale;
        }
    }
}

static bool vibevoice_bitnet_act_quant_enabled() {
    static const bool on = [] {
        const char* v = crispasr_env::get("CRISPASR_VIBEVOICE_BITNET_ACT_QUANT");
        return v && v[0] == '1';
    }();
    return on;
}

static ggml_tensor* vibevoice_aq(ggml_context* ctx, ggml_tensor* x) {
    if (!vibevoice_bitnet_act_quant_enabled())
        return x;
    return ggml_map_custom1(ctx, x, vibevoice_bitnet_act_quant_cb, GGML_N_TASKS_MAX, nullptr);
}

// Defined below, next to the MT19937 it shares with the TTS diffusion sampler.
static void vibevoice_sample_acoustic_posterior(std::vector<float>& at_mean, uint32_t seed, int verbosity);

extern "C" float* vibevoice_encode_speech(struct vibevoice_context* ctx, const float* samples, int n_samples,
                                          int* n_frames, int* d_lm) {
    if (!ctx || !samples || n_samples <= 0)
        return nullptr;
    int T_at = 0, vd_at = 0, T_st = 0, vd_st = 0;
    auto at_mean = run_encoder_stage(ctx, "at_enc", samples, n_samples, &T_at, &vd_at);
    if (at_mean.empty())
        return nullptr;
    auto st_mean = run_encoder_stage(ctx, "st_enc", samples, n_samples, &T_st, &vd_st);
    if (st_mean.empty())
        return nullptr;
    if (T_at != T_st) {
        fprintf(stderr, "vibevoice: frame mismatch at=%d st=%d\n", T_at, T_st);
        return nullptr;
    }
    // Upstream's ASR path does NOT feed the acoustic encoder's mean to the
    // connector — it SAMPLES the sigma-VAE posterior first
    // (modeling_vibevoice_asr.py:
    //   audio_tokens = encoder_output.sample(dist_type=std_dist_type)[0]
    // with std_dist_type='gaussian' and fix_std=0.5, i.e.
    //   value = fix_std / 0.8                    -> 0.625
    //   std   = randn(batch) * value             -> ONE scalar per clip
    //   x     = mean + std * randn_like(mean)
    // ). 0xShug0/audio.cpp does the same (sample_vibevoice_acoustic_latents_
    // gaussian, speech_encoder.cpp). We have always used the mean, which is the
    // std=0 draw.
    //
    // Opt-in, because it is a real divergence but not one that fixes anything
    // measurable here (#369): on the five Korean fixtures in that issue it
    // changes the wrong answers into different wrong answers and leaves the
    // right ones right. It also makes output seed-dependent, which the mean
    // path is not. CRISPASR_VIBEVOICE_ASR_SAMPLE=1 enables it.
    //
    // Distribution-faithful, not bit-identical to torch: torch's CPU normal_
    // generator would have to be reimplemented to reproduce a given seed's
    // draw, and nothing here needs that.
    const char* sample_env = crispasr_env::get("CRISPASR_VIBEVOICE_ASR_SAMPLE");
    const bool sample_posterior = sample_env ? sample_env[0] == '1' : ctx->model.hp.asr_streaming;
    if (sample_posterior)
        vibevoice_sample_acoustic_posterior(at_mean, ctx->params.seed, ctx->params.verbosity);

    auto at_feat = run_connector_stage(ctx, "at_conn", at_mean.data(), T_at, vd_at);
    auto st_feat = run_connector_stage(ctx, "se_conn", st_mean.data(), T_st, vd_st);
    if (at_feat.empty() || st_feat.empty())
        return nullptr;

    int dlm = ctx->model.hp.d_lm;
    float* out = (float*)malloc((size_t)T_at * dlm * sizeof(float));
    for (int i = 0; i < T_at * dlm; i++)
        out[i] = at_feat[i] + st_feat[i];
    if (n_frames)
        *n_frames = T_at;
    if (d_lm)
        *d_lm = dlm;
    return out;
}

// ====================================================================
// Transcribe
// ====================================================================

// Defined later in this file (Qwen2 tokenizer encode section); forward
// declared so vibevoice_transcribe_impl can use it for --context injection.
static std::vector<int32_t> tokenize_text_bpe_vocab_rank(const vibevoice_model& m, const std::string& text);

// Shared Qwen2 decoder used by batch ASR and the native streaming session.
// The active KV tensors belong either to the context (batch) or are swapped in
// from a stream for the duration of one serialized decoder call.
// The output holds logits for the last `n_logits` of the n_tokens inputs.
static ggml_cgraph* vibevoice_build_asr_decoder_graph(vibevoice_context* ctx, int n_tokens, int n_past, int n_logits) {
    auto& m = ctx->model;
    auto& hp = m.hp;
    auto G = [&](const std::string& name) -> ggml_tensor* {
        auto it = m.tensors.find(name);
        return it != m.tensors.end() ? it->second : nullptr;
    };

    size_t mem = ctx->compute_meta.size();
    ggml_init_params ip = {mem, ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    const ggml_context_ptr ctx0_owner(ctx0);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 65536, false);

    ggml_tensor* embeds = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.d_lm, n_tokens);
    ggml_set_name(embeds, "dec_input");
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

    const core_attn::KvSelfAttnParams kvp = {
        /*n_heads*/ hp.n_heads,
        /*n_kv_heads*/ hp.n_kv_heads,
        /*head_dim*/ hp.head_dim,
        /*n_kv_grp*/ hp.n_heads / hp.n_kv_heads,
        /*n_ctx_orig*/ 0,
        /*rope_theta*/ hp.rope_theta,
        /*rope_beta_fast*/ 0.0f,
        /*rope_beta_slow*/ 0.0f,
        /*attn_scale*/ 1.0f / sqrtf((float)hp.head_dim),
        /*qk_norm_eps*/ 0.0f,
        /*gqa_mode*/ core_attn::GQA_NATIVE,
        /*rope_type*/ GGML_ROPE_TYPE_NEOX, // Qwen2 uses NEOX RoPE
    };

    const bool view_kv = core_attn::view_kv_enabled(ctx->backend, "CRISPASR_VIBEVOICE_VIEW_KV");

    ggml_tensor* cur = embeds;
    for (int il = 0; il < hp.n_lm_layers; il++) {
        char p[64];
        snprintf(p, sizeof(p), "lm.layers.%d", il);
        ggml_tensor* residual = cur;

        // Pre-RMSNorm
        cur = ggml_rms_norm(ctx0, cur, 1e-6f);
        cur = ggml_mul(ctx0, cur, G(std::string(p) + ".attn_ln.weight"));

        // Qwen2 has bias on Q and K projections.
        // Apply Q/K projections with bias BEFORE kv_self_attn,
        // then pass identity weights so kv_self_attn skips the projection.
        // Actually simpler: inline the attention with bias.
        {
            ggml_tensor* q_w = G(std::string(p) + ".attn.q_proj.weight");
            ggml_tensor* k_w = G(std::string(p) + ".attn.k_proj.weight");
            ggml_tensor* v_w = G(std::string(p) + ".attn.v_proj.weight");
            ggml_tensor* o_w = G(std::string(p) + ".attn.o_proj.weight");
            ggml_tensor* q_b = G(std::string(p) + ".attn.q_proj.bias");
            ggml_tensor* k_b = G(std::string(p) + ".attn.k_proj.bias");
            ggml_tensor* v_b = G(std::string(p) + ".attn.v_proj.bias");

            int T_cur = (int)cur->ne[1];
            int Lk = n_past + T_cur;

            // Q, K, V projections with bias
            // BitNet quantizes the INPUT of every projection, so q/k/v share a
            // single quantization of `cur` — what one activation_quant()
            // ahead of three BitLinears does.
            ggml_tensor* cur_q = vibevoice_aq(ctx0, cur);
            ggml_tensor* Q = ggml_mul_mat(ctx0, q_w, cur_q);
            if (q_b)
                Q = ggml_add(ctx0, Q, q_b);
            ggml_tensor* K = ggml_mul_mat(ctx0, k_w, cur_q);
            if (k_b)
                K = ggml_add(ctx0, K, k_b);
            ggml_tensor* V = ggml_mul_mat(ctx0, v_w, cur_q);
            if (v_b)
                V = ggml_add(ctx0, V, v_b);

            // Reshape for multi-head
            Q = ggml_reshape_3d(ctx0, Q, kvp.head_dim, kvp.n_heads, T_cur);
            K = ggml_reshape_3d(ctx0, K, kvp.head_dim, kvp.n_kv_heads, T_cur);
            V = ggml_reshape_3d(ctx0, V, kvp.head_dim, kvp.n_kv_heads, T_cur);

            // RoPE
            Q = ggml_rope_ext(ctx0, Q, positions, nullptr, kvp.head_dim, GGML_ROPE_TYPE_NEOX, 0, kvp.rope_theta, 1.0f,
                              0.0f, 1.0f, 0.0f, 0.0f);
            K = ggml_rope_ext(ctx0, K, positions, nullptr, kvp.head_dim, GGML_ROPE_TYPE_NEOX, 0, kvp.rope_theta, 1.0f,
                              0.0f, 1.0f, 0.0f, 0.0f);

            // Write K, V to cache
            ggml_tensor* K_perm = ggml_permute(ctx0, K, 0, 2, 1, 3);
            ggml_tensor* V_perm = ggml_permute(ctx0, V, 0, 2, 1, 3);
            ggml_tensor* k_view = ggml_view_4d(ctx0, ctx->kv_k, kvp.head_dim, T_cur, kvp.n_kv_heads, 1,
                                               ctx->kv_k->nb[1], ctx->kv_k->nb[2], ctx->kv_k->nb[3],
                                               (size_t)il * ctx->kv_k->nb[3] + (size_t)n_past * ctx->kv_k->nb[1]);
            ggml_tensor* v_view = ggml_view_4d(ctx0, ctx->kv_v, kvp.head_dim, T_cur, kvp.n_kv_heads, 1,
                                               ctx->kv_v->nb[1], ctx->kv_v->nb[2], ctx->kv_v->nb[3],
                                               (size_t)il * ctx->kv_v->nb[3] + (size_t)n_past * ctx->kv_v->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, K_perm, k_view));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, V_perm, v_view));

            // Read full K, V from cache. flash_attn_ext takes the strided
            // views as they are; without view_kv every step copies the whole
            // history of every layer first.
            ggml_tensor* Kfull = ggml_view_3d(ctx0, ctx->kv_k, kvp.head_dim, Lk, kvp.n_kv_heads, ctx->kv_k->nb[1],
                                              ctx->kv_k->nb[2], (size_t)il * ctx->kv_k->nb[3]);
            ggml_tensor* Vfull = ggml_view_3d(ctx0, ctx->kv_v, kvp.head_dim, Lk, kvp.n_kv_heads, ctx->kv_v->nb[1],
                                              ctx->kv_v->nb[2], (size_t)il * ctx->kv_v->nb[3]);
            if (!view_kv) {
                Kfull = ggml_cont(ctx0, Kfull);
                Vfull = ggml_cont(ctx0, Vfull);
            }

            // Permute Q for flash-attn: [hd, T, nh]. One row has the same
            // layout either way, so it needs no copy.
            Q = view_kv && T_cur == 1 ? ggml_reshape_3d(ctx0, Q, kvp.head_dim, 1, kvp.n_heads)
                                      : ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));

            // Flash attention (native GQA).
            //
            // GGML_PREC_F32 is set explicitly, matching 0xShug0/audio.cpp
            // (`attention_precision = GGML_PREC_F32` in its Qwen decoder) and
            // the fp32 softmax/accumulation of the PyTorch reference.
            //
            // On CPU this is a NO-OP and was verified as one: ggml's
            // ggml_compute_forward_flash_attn_ext dispatches GGML_PREC_DEFAULT
            // and GGML_PREC_F32 to the same F32-accumulator kernel. It bites on
            // GPU — ggml-metal-device.m branches on `fa_prec == GGML_PREC_F32`,
            // and CUDA/Vulkan likewise pick an F16-accumulation path otherwise.
            //
            // That asymmetry matches the one thing #369's reporter could not
            // explain: their Windows/Vulkan run and my macOS/CPU run agreed
            // character-for-character on the file that keeps its language cue
            // and diverged on the one that loses it. F16 accumulation is
            // exactly where backend kernels differ, and only a knife-edge
            // input surfaces it. CRISPASR_VIBEVOICE_ATTN_PREC=default restores
            // ggml's default for A/B.
            static const bool attn_prec_f32 = [] {
                const char* v = crispasr_env::get("CRISPASR_VIBEVOICE_ATTN_PREC");
                return !(v && strcmp(v, "default") == 0);
            }();
            ggml_tensor* attn_out = ggml_flash_attn_ext(ctx0, Q, Kfull, Vfull, causal_mask, kvp.attn_scale, 0.0f, 0.0f);
            if (attn_prec_f32)
                ggml_prec_set_acc(attn_out, GGML_PREC_F32);

            attn_out = ggml_reshape_2d(ctx0, attn_out, hp.d_lm, T_cur);
            attn_out = ggml_mul_mat(ctx0, o_w, vibevoice_aq(ctx0, attn_out));

            cur = ggml_add(ctx0, residual, attn_out);
        }

        // FFN: RMSNorm + SwiGLU
        residual = cur;
        cur = ggml_rms_norm(ctx0, cur, 1e-6f);
        cur = ggml_mul(ctx0, cur, G(std::string(p) + ".ffn_ln.weight"));
        ggml_tensor* gate_w = G(std::string(p) + ".ffn.gate.weight");
        ggml_tensor* up_w = G(std::string(p) + ".ffn.up.weight");
        ggml_tensor* down_w = G(std::string(p) + ".ffn.down.weight");
        ggml_tensor* ffn = nullptr;
        if (vibevoice_bitnet_act_quant_enabled()) {
            // swiglu() inlined so down_proj's input is quantized too. It is a
            // BitLinear like the other six, and covering only the easy call
            // sites would make a null result meaningless.
            ggml_tensor* cur_q = vibevoice_aq(ctx0, cur);
            ggml_tensor* gate = ggml_mul_mat(ctx0, gate_w, cur_q);
            ggml_tensor* up = ggml_mul_mat(ctx0, up_w, cur_q);
            ggml_tensor* mlp = ggml_mul(ctx0, ggml_silu(ctx0, gate), up);
            ffn = ggml_mul_mat(ctx0, down_w, vibevoice_aq(ctx0, mlp));
        } else {
            ffn = core_ffn::swiglu(ctx0, cur, gate_w, up_w, down_w);
        }
        cur = ggml_add(ctx0, residual, ffn);
    }

    // Final RMSNorm
    cur = ggml_rms_norm(ctx0, cur, 1e-6f);
    cur = ggml_mul(ctx0, cur, G("lm.norm.weight"));

    // LM head: VibeVoice-ASR-7B has a SEPARATE lm_head.weight (not tied to tok_emb).
    // Fall back to tok_emb if lm_head is absent (older 1.5B converts may tie).
    if (n_logits < n_tokens)
        cur = ggml_view_2d(ctx0, cur, hp.d_lm, n_logits, cur->nb[1], (size_t)(n_tokens - n_logits) * cur->nb[1]);
    ggml_tensor* lm_head_w = G("lm_head.weight");
    if (!lm_head_w)
        lm_head_w = G("lm.tok_emb.weight");
    cur = ggml_mul_mat(ctx0, lm_head_w, cur);

    ggml_set_name(cur, "logits");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);
    return gf;
}

// `logits` receives (vocab, n_logits), for the last n_logits inputs.
static bool vibevoice_run_asr_decoder(vibevoice_context* ctx, const float* embeds, int n_tokens, int n_past,
                                      std::vector<float>& logits, int n_logits = 1) {
    auto& hp = ctx->model.hp;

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

    ggml_cgraph* gf = vibevoice_build_asr_decoder_graph(ctx, n_tokens, n_past, n_logits);
    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
        return false;

    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "dec_input"), embeds, 0,
                            (size_t)hp.d_lm * n_tokens * sizeof(float));
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "positions"), positions.data(), 0,
                            positions.size() * sizeof(int32_t));
    if (n_tokens > 1)
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "causal_mask"), mask.data(), 0,
                                mask.size() * sizeof(ggml_fp16_t));

    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS)
        return false;

    ggml_tensor* lt = ggml_graph_get_tensor(gf, "logits");
    logits.resize((size_t)ggml_nelements(lt));
    ggml_backend_tensor_get(lt, logits.data(), 0, logits.size() * sizeof(float));
    return true;
}

// CRISPASR_VIBEVOICE_ASR_DRAFT=0 decodes one token per pass.
static bool vibevoice_asr_draft_enabled() {
    const char* e = crispasr_env::get("CRISPASR_VIBEVOICE_ASR_DRAFT");
    return !(e && strcmp(e, "0") == 0);
}

// Internal: shared implementation for `vibevoice_transcribe` and
// `vibevoice_transcribe_with_probs`. When `out_token_ids` and
// `out_token_probs` are non-null, both are populated in lock-step with the
// emitted (non-stop) tokens. `context` is optional hotword/metadata text
// (NULL/empty/whitespace-only falls back to the default prompt). Returns
// malloc'd UTF-8 transcript.
static char* vibevoice_transcribe_impl(struct vibevoice_context* ctx, const float* samples, int n_samples,
                                       std::vector<int32_t>* out_token_ids, std::vector<float>* out_token_probs,
                                       const char* context) {
    if (!ctx || !samples || n_samples <= 0)
        return nullptr;

    auto& m = ctx->model;
    auto& hp = m.hp;
    const char* dump_dir = crispasr_env::get("CRISPASR_VIBEVOICE_DUMP_DIR");

    if (!vibevoice_has_asr(ctx)) {
        fprintf(stderr, "vibevoice: error: this checkpoint does not support ASR. Base VibeVoice-1.5B/7B and "
                        "VibeVoice-Realtime are TTS models; tokenizer encoders alone do not grant transcription.\n"
                        "  Use a GGUF converted from microsoft/VibeVoice-ASR or "
                        "microsoft/VibeVoice-ASR-Streaming-1.5B.\n");
        return nullptr;
    }

    vibevoice_bench_stage _bs_total("transcribe_total");

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "vibevoice: %d samples (%.2fs at 24kHz)\n", n_samples, n_samples / 24000.0f);

    // 1-4. Encode raw audio into combined acoustic+semantic speech features
    // via the shared vibevoice_encode_speech() stage API (encoder+encoder+
    // connector+connector+sum). Its encoder calls internally chunk long
    // audio to avoid a CUDA int32 overflow (see run_encoder_stage above)
    // while the LLM decode below still runs as a single pass over the
    // whole feature sequence, so global context / diarization consistency
    // across the recording is unaffected.
    std::vector<float> speech_features;
    int T_audio = 0;
    {
        int n_frames = 0, d_lm_out = 0;
        float* feat = vibevoice_encode_speech(ctx, samples, n_samples, &n_frames, &d_lm_out);
        if (!feat) {
            fprintf(stderr, "vibevoice: encoder/connector failed\n");
            return nullptr;
        }
        speech_features.assign(feat, feat + (size_t)n_frames * d_lm_out);
        free(feat);
        T_audio = n_frames;
    }

    // Debug: optionally inject Python reference features (whole-buffer
    // override of the features computed above; only used for short
    // single-chunk reference clips in stage-diff testing).
    const char* ref_features_path = crispasr_env::get("CRISPASR_VIBEVOICE_REF_FEATURES");
    if (ref_features_path && ref_features_path[0]) {
        FILE* f = fopen(ref_features_path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            int n = (int)(ftell(f) / sizeof(float));
            fseek(f, 0, SEEK_SET);
            // Reference is [T, d_lm] = [83, 1536]
            if (n <= 0 || n % hp.d_lm != 0) {
                fprintf(stderr,
                        "vibevoice: VIBEVOICE_REF_FEATURES '%s' has %d floats, not a positive multiple of "
                        "d_lm=%d -- ignoring\n",
                        ref_features_path, n, hp.d_lm);
                fclose(f);
            } else {
                int T_ref = n / hp.d_lm;
                speech_features.assign((size_t)T_ref * hp.d_lm, 0.0f);
                size_t rd = fread(speech_features.data(), sizeof(float), speech_features.size(), f);
                fclose(f);
                if (rd != speech_features.size()) {
                    fprintf(stderr, "vibevoice: VIBEVOICE_REF_FEATURES '%s' short read (%zu of %zu floats)\n",
                            ref_features_path, rd, speech_features.size());
                    return nullptr;
                }
                fprintf(stderr, "vibevoice: INJECTING reference features [%d, %d] from %s\n", T_ref, hp.d_lm,
                        ref_features_path);
                T_audio = T_ref;
            }
        }
    }

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "vibevoice: speech features combined: [%d, %d]\n", T_audio, hp.d_lm);

    // 5. Build prompt matching upstream's VibeVoice-ASR processor. The token
    // tables live in core/vibevoice_asr_prompt.h with their expected text and a
    // decode-them-back unit test — see the header for why (#369: the old inline
    // table had four wrong ids and the comment described the intent, so the
    // model was asked to transcribe with the word "transcribe" missing).
    namespace vvp = core_vibevoice_asr_prompt;
    const int AUDIO_BOS = vvp::AUDIO_BOS;
    const int AUDIO_TOKEN = vvp::AUDIO_PAD;
    const int AUDIO_EOS = vvp::AUDIO_EOS;
    const int EOS_TOKEN = vvp::EOS;
    const int IM_END = vvp::IM_END; // decode stop, below

    // CRISPASR_VIBEVOICE_ASR_PROMPT:
    //   (unset)              fixed prompt (default)
    //   legacy               the exact pre-#369 prompt, for A/B
    //   no-assistant-header  upstream's literal token sequence — see below
    const char* prompt_mode_env = crispasr_env::get("CRISPASR_VIBEVOICE_ASR_PROMPT");
    const std::string prompt_mode = prompt_mode_env ? prompt_mode_env : "";
    const bool legacy_prompt = prompt_mode == "legacy";
    // Upstream's prompt stops at "<|im_end|>\n": VibeVoiceASRProcessor accepts
    // add_generation_prompt and never forwards it, and audio.cpp passes false.
    // We keep the "<|im_start|>assistant\n" generation prompt anyway, because
    // MEASURED on this checkpoint the upstream form generates ZERO tokens — the
    // first sampled token after "<|im_end|>\n" is itself a stop token, so the
    // model ends the document instead of answering. Pre-seeding the assistant
    // turn is what the model would have had to emit next in any case.
    const bool assistant_header = prompt_mode != "no-assistant-header";
    // JSON-keys instruction for the 7B, plain text for the 1.5B — the split
    // Microsoft's own runtime makes (VibeASR.cpp utils/prompt_builder.h: "text"
    // format is the 1.5B, "json" the 7B, and it defaults to text). We had sent
    // every checkpoint the 7B form because ours came from the PYTHON processor,
    // which only targets the 7B. Keyed on d_lm rather than the backend alias so
    // it follows the weights: 1536 = 1.5B (incl. vibevoice-asr-bitnet),
    // 3584 = 7B. CRISPASR_VIBEVOICE_ASR_PROMPT=json|text forces either.
    const bool plain_prompt = legacy_prompt           ? false
                              : prompt_mode == "text" ? true
                              : prompt_mode == "json" ? false
                                                      : (hp.d_lm <= 2048);

    std::vector<int> system_tokens = vvp::system_user_header();
    if (legacy_prompt) {
        // The pre-#369 system block carried a stray "\n" before <|im_end|>.
        system_tokens.insert(system_tokens.begin() + 20, vvp::NEWLINE);
    }

    float dur = n_samples / 24000.0f;
    char dur_str[16];
    snprintf(dur_str, sizeof(dur_str), "%.2f", dur);

    // Match Python's `context_info and context_info.strip()` truthiness check.
    std::string context_trimmed;
    if (context) {
        const char* b = context;
        const char* e = context + strlen(context);
        auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
        while (b < e && is_ws(*b))
            b++;
        while (e > b && is_ws(*(e - 1)))
            e--;
        context_trimmed.assign(b, e);
    }

    std::vector<int> suffix_tokens;
    if (!context_trimmed.empty()) {
        // Only the user's own text needs a runtime BPE pass; everything around
        // it is a fixed template and comes from the verified tables. Tokenize
        // it with a leading space so it merges the way upstream's single-string
        // `... extra info: {context}` does.
        suffix_tokens = vvp::suffix_context_head(dur_str);
        const std::string spaced = " " + context_trimmed;
        auto ctx_ids = !m.merge_rank.empty() ? core_bpe::tokenize_qwen(m.token_to_id, m.merge_rank, spaced)
                                             : tokenize_text_bpe_vocab_rank(m, spaced);
        suffix_tokens.insert(suffix_tokens.end(), ctx_ids.begin(), ctx_ids.end());
        const auto tail = plain_prompt ? vvp::suffix_context_tail_plain() : vvp::suffix_context_tail();
        suffix_tokens.insert(suffix_tokens.end(), tail.begin(), tail.end());

        if (ctx->params.verbosity >= 1)
            fprintf(stderr, "vibevoice: context injected: %zu tokens for %zu-char context string\n",
                    suffix_tokens.size(), context_trimmed.size());
    } else if (legacy_prompt) {
        suffix_tokens = vvp::suffix_head(dur_str);
        const int legacy_mid[] = {
            6546, 7699, 11, 4587, 38840, 432, 449,   1493, // (decodes to " configuration audio,thonPEND itiz these")
            6894, 25,                                      // keys:
            5145, 882,  11, 3972, 882,   11,  29073, 3034, 11, 8883, // Start time, End time, Speaker ID, Content
        };
        suffix_tokens.insert(suffix_tokens.end(), std::begin(legacy_mid), std::end(legacy_mid));
    } else if (plain_prompt) {
        suffix_tokens = vvp::suffix_no_context_plain(dur_str);
    } else {
        suffix_tokens = vvp::suffix_no_context(dur_str);
    }
    const auto suffix_tail = vvp::prompt_tail(assistant_header);
    suffix_tokens.insert(suffix_tokens.end(), suffix_tail.begin(), suffix_tail.end());

    // Build full token sequence
    std::vector<int> prompt_tokens;
    prompt_tokens.insert(prompt_tokens.end(), system_tokens.begin(), system_tokens.end());
    prompt_tokens.push_back(AUDIO_BOS);
    int speech_start_pos = (int)prompt_tokens.size();
    for (int i = 0; i < T_audio; i++)
        prompt_tokens.push_back(AUDIO_TOKEN);
    prompt_tokens.push_back(AUDIO_EOS);
    prompt_tokens.insert(prompt_tokens.end(), suffix_tokens.begin(), suffix_tokens.end());
    int prefix_len = (int)prompt_tokens.size();

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "vibevoice: prompt: %d tokens (speech at %d-%d)\n", prefix_len, speech_start_pos,
                speech_start_pos + T_audio - 1);

    // 6. Embed all tokens, then replace speech positions with speech features.
    // Use ggml_get_rows so quantized token embedding tables are handled by the backend.
    std::vector<int32_t> prompt_ids(prompt_tokens.begin(), prompt_tokens.end());
    vibevoice_dump_i32(dump_dir, "prompt_ids", prompt_ids.data(), prompt_ids.size());
    vibevoice_dump_f32(dump_dir, "speech_features", speech_features.data(), speech_features.size());
    std::vector<float> prefix_embeds = run_token_embedding_lookup(ctx, prompt_ids.data(), (int)prompt_ids.size());
    if (prefix_embeds.size() != (size_t)prefix_len * hp.d_lm) {
        fprintf(stderr, "vibevoice: token embedding lookup failed\n");
        return nullptr;
    }
    // Replace speech positions with combined features (no scaling — ASR variant
    // doesn't apply speech_scaling_factor; that's only in the base TTS model)
    for (int i = 0; i < T_audio; i++) {
        int pos = speech_start_pos + i;
        memcpy(prefix_embeds.data() + pos * hp.d_lm, speech_features.data() + i * hp.d_lm, hp.d_lm * sizeof(float));
    }
    vibevoice_dump_f32(dump_dir, "prefix_embeds", prefix_embeds.data(), prefix_embeds.size());

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "vibevoice: prefix embedded (%d tokens)\n", prefix_len);

    // 7. Allocate KV cache for Qwen2 decoder
    int max_gen = vibevoice_resolve_max_new_tokens(ctx->params.max_new_tokens, n_samples);
    int max_ctx = prefix_len + max_gen;
    const ggml_type asr_kv_type = GGML_TYPE_F16;
    if (!ctx->kv_k || ctx->kv_max_ctx < max_ctx || ctx->kv_k->type != asr_kv_type) {
        if (ctx->kv_ctx)
            ggml_free(ctx->kv_ctx);
        if (ctx->kv_buf)
            ggml_backend_buffer_free(ctx->kv_buf);

        int hd = hp.head_dim;
        int nkv = hp.n_kv_heads;
        int nl = hp.n_lm_layers;
        size_t k_size = (size_t)ggml_type_size(asr_kv_type) * hd * max_ctx * nkv * nl;
        ggml_init_params kp = {2 * ggml_tensor_overhead(), nullptr, true};
        ctx->kv_ctx = ggml_init(kp);
        ctx->kv_k = ggml_new_tensor_4d(ctx->kv_ctx, asr_kv_type, hd, max_ctx, nkv, nl);
        ctx->kv_v = ggml_new_tensor_4d(ctx->kv_ctx, asr_kv_type, hd, max_ctx, nkv, nl);
        ctx->kv_buf = ggml_backend_alloc_buffer(ctx->backend, 2 * k_size);
        uint8_t* base = (uint8_t*)ggml_backend_buffer_get_base(ctx->kv_buf);
        ggml_backend_tensor_alloc(ctx->kv_buf, ctx->kv_k, base);
        ggml_backend_tensor_alloc(ctx->kv_buf, ctx->kv_v, base + k_size);
        ctx->kv_max_ctx = max_ctx;
        if (ctx->params.verbosity >= 1)
            fprintf(stderr, "vibevoice: KV cache: %d ctx, %zu MB (reallocated)\n", max_ctx, 2 * k_size / (1024 * 1024));
    }
    ggml_backend_buffer_clear(ctx->kv_buf, 0);
    ctx->kv_n_used = 0;

    // 8. Qwen2 decoder graph is shared with native streaming.
    auto run_decoder = [&](const float* embeds, int n_tokens, int n_past, std::vector<float>& logits,
                           int n_logits = 1) {
        return vibevoice_run_asr_decoder(ctx, embeds, n_tokens, n_past, logits, n_logits);
    };

    // 9. Prefill
    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "vibevoice: prefilling %d tokens...\n", prefix_len);

    std::vector<float> logits;
    {
        vibevoice_bench_stage _bs("asr_prefill");
        if (!run_decoder(prefix_embeds.data(), prefix_len, 0, logits)) {
            fprintf(stderr, "vibevoice: prefill failed\n");
            return nullptr;
        }
    }
    ctx->kv_n_used = prefix_len;
    vibevoice_dump_f32(dump_dir, "prefill_logits", logits.data(), logits.size());

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "vibevoice: prefill done\n");

    // 10. Autoregressive generation
    // Token pick: argmax + optional softmax prob. Vibevoice's vocab is
    // Qwen2.5 (~152k); softmax is gated behind out_p so the legacy
    // text-only path stays bit-identical to before.
    const bool capture_probs = (out_token_ids && out_token_probs);
    // Opt-in frequency penalty (#610): subtract penalty * times generated from
    // each logit, so a greedy repetition loop can be broken. Off by default,
    // which keeps the pick bit-identical to plain argmax.
    const float freq_pen = ctx->asr_frequency_penalty;
    std::vector<int> token_counts(freq_pen > 0.0f ? (size_t)hp.vocab_size : 0);
    std::vector<float> penalized;
    auto pick = [&](const std::vector<float>& lg_in, float* out_p) -> int {
        const std::vector<float>* lgp = &lg_in;
        if (freq_pen > 0.0f) {
            penalized = lg_in;
            const size_t n = std::min(penalized.size(), token_counts.size());
            for (size_t i = 0; i < n; i++)
                if (token_counts[i] > 0)
                    penalized[i] -= freq_pen * (float)token_counts[i];
            lgp = &penalized;
        }
        const std::vector<float>& lg = *lgp;
        int best = 0;
        float bv = lg[0];
        for (int i = 1; i < (int)lg.size(); i++)
            if (lg[i] > bv) {
                bv = lg[i];
                best = i;
            }
        if (out_p) {
            float s = 0.f;
            for (int i = 0; i < (int)lg.size(); i++)
                s += expf(lg[i] - bv);
            *out_p = (s > 0.f) ? (1.0f / s) : 0.0f;
        }
        return best;
    };

    // Qwen2.5 chat template's natural assistant-turn stop is <|im_end|> (IM_END).
    // <|endoftext|> (EOS_TOKEN) is end-of-document, not end-of-turn — the model
    // emits IM_END at the end of its response. Stopping only on EOS_TOKEN runs
    // decode to max_gen for every call (cf. gemma4 same-bug LEARNINGS #9).
    auto is_stop = [&](int tok) { return tok == IM_END || tok == EOS_TOKEN; };

    std::vector<int> output_tokens;
    std::vector<float> output_probs;
    float prob = 0.0f;
    int cur_token = pick(logits, capture_probs ? &prob : nullptr);
    auto count_token = [&](int tok) {
        if (tok >= 0 && (size_t)tok < token_counts.size())
            token_counts[(size_t)tok]++;
    };
    if (!is_stop(cur_token)) {
        output_tokens.push_back(cur_token);
        count_token(cur_token);
        if (capture_probs)
            output_probs.push_back(prob);
    }

    if (ctx->params.verbosity >= 2)
        fprintf(stderr, "  prefill → token=%d\n", cur_token);

    // Each pass takes the newest token plus a guess at what follows it, and
    // returns logits after every one of them. Rows are picked in order; the
    // first that disagrees with the guess ends the pass, and the next pass
    // overwrites the cache behind it.
    const bool use_draft = vibevoice_asr_draft_enabled();
    core_vibevoice::AnswerDrafter drafter(m.token_to_id);
    auto feed_drafter = [&](int tok) {
        if (use_draft && tok >= 0 && tok < (int)m.vocab.size())
            drafter.accept(tok, m.vocab[tok]);
    };
    if (!is_stop(cur_token))
        feed_drafter(cur_token);

    int n_passes = 0;
    {
        vibevoice_bench_stage _bs("asr_decode");
        std::vector<float> row;
        for (int step = 0; step < max_gen && !is_stop(cur_token);) {
            std::vector<int32_t> batch = {cur_token};
            if (use_draft) {
                const std::vector<int32_t> guess = drafter.draft();
                batch.insert(batch.end(), guess.begin(), guess.end());
                batch.resize(std::min(batch.size(), (size_t)(max_gen - step)));
            }
            const int n_batch = (int)batch.size();
            std::vector<float> tok_emb = run_token_embedding_lookup(ctx, batch.data(), n_batch);
            if (tok_emb.size() != (size_t)n_batch * hp.d_lm)
                break;
            if (!run_decoder(tok_emb.data(), n_batch, prefix_len + step, logits, n_batch))
                break;
            n_passes++;

            const size_t n_vocab = logits.size() / (size_t)n_batch;
            for (int r = 0; r < n_batch; r++) {
                row.assign(logits.begin() + (ptrdiff_t)(r * n_vocab), logits.begin() + (ptrdiff_t)((r + 1) * n_vocab));
                if (step < 4) {
                    char name[64];
                    snprintf(name, sizeof(name), "step_%03d_logits", step);
                    vibevoice_dump_f32(dump_dir, name, row.data(), row.size());
                }

                cur_token = pick(row, capture_probs ? &prob : nullptr);
                step++;
                if (is_stop(cur_token))
                    break;
                output_tokens.push_back(cur_token);
                count_token(cur_token);
                feed_drafter(cur_token);
                if (capture_probs)
                    output_probs.push_back(prob);

                if (ctx->params.verbosity >= 2 && step <= 5)
                    fprintf(stderr, "  gen %d: token=%d\n", step - 1, cur_token);
                if (r + 1 < n_batch && cur_token != batch[r + 1])
                    break;
            }
        }
    }
    if (capture_probs) {
        out_token_ids->assign(output_tokens.begin(), output_tokens.end());
        *out_token_probs = output_probs;
    }

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "vibevoice: generated %d tokens in %d passes\n", (int)output_tokens.size(), n_passes);
    if (!output_tokens.empty()) {
        std::vector<int32_t> output_ids(output_tokens.begin(), output_tokens.end());
        vibevoice_dump_i32(dump_dir, "generated_ids", output_ids.data(), output_ids.size());
    }

    // Debug: dump first 20 generated tokens
    if (crispasr_env::get("CRISPASR_VIBEVOICE_DEBUG")) {
        fprintf(stderr, "vibevoice: first 20 tokens: [");
        for (int i = 0; i < std::min((int)output_tokens.size(), 20); i++) {
            int tid = output_tokens[i];
            const char* piece = (tid >= 0 && tid < (int)m.vocab.size()) ? m.vocab[tid].c_str() : "?";
            fprintf(stderr, "%s%d(%s)", i ? ", " : "", tid, piece);
        }
        fprintf(stderr, "]\n");

        // Also dump logits from first decode step for comparison
        fprintf(stderr, "vibevoice: first-step logits top-5: ");
        // Re-run first step just for logging if we kept logits
    }

    // 11. Detokenize using embedded vocabulary
    std::string result;
    for (int tid : output_tokens) {
        if (tid >= 0 && tid < (int)m.vocab.size()) {
            const std::string& piece = m.vocab[tid];
            // Skip special tokens (start with <| and end with |>)
            if (piece.size() >= 4 && piece[0] == '<' && piece[1] == '|')
                continue;
            result += decode_qwen_piece(piece);
        }
    }

    if (result.empty()) {
        if (crispasr_env::get("CRISPASR_VIBEVOICE_DEBUG")) {
            fprintf(stderr, "vibevoice: result is EMPTY after detokenization (all tokens were special)\n");
        }
        return nullptr;
    }

    char* out = (char*)malloc(result.size() + 1);
    memcpy(out, result.c_str(), result.size());
    out[result.size()] = '\0';
    return out;
}

// ====================================================================
// TTS: Flow Matching + σ-VAE Decoder
// ====================================================================

// ── Byte-level Qwen2 tokenizer (encode direction) ──────────────────────────

// GPT-2 byte encoder: maps raw byte (0-255) → unicode codepoint used in vocab.
static const std::vector<int>& qwen_byte_encoder() {
    static std::vector<int> enc(256, -1);
    static bool initialized = false;
    if (initialized)
        return enc;

    std::vector<int> bs, cs;
    for (int b = 0x21; b <= 0x7e; ++b) {
        bs.push_back(b);
        cs.push_back(b);
    }
    for (int b = 0xa1; b <= 0xac; ++b) {
        bs.push_back(b);
        cs.push_back(b);
    }
    for (int b = 0xae; b <= 0xff; ++b) {
        bs.push_back(b);
        cs.push_back(b);
    }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        bool found = false;
        for (int x : bs)
            if (x == b) {
                found = true;
                break;
            }
        if (!found) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    for (size_t i = 0; i < bs.size(); ++i)
        enc[bs[i]] = cs[i];
    initialized = true;
    return enc;
}

// Greedy longest-match tokenizer: convert text to byte-encoded string,
// then greedily match the longest vocab entry at each position.
// This approximates BPE well for common words (exact match) and falls
// back to single-byte tokens for unknown substrings.
static std::vector<int32_t> tokenize_text_greedy(const vibevoice_model& m, const char* text) {
    // Build vocab lookup (once per model)
    auto& vocab_map = m.greedy_vocab_map;
    auto& max_token_len = m.greedy_max_token_len;
    if (vocab_map.empty() && !m.vocab.empty()) {
        for (int i = 0; i < (int)m.vocab.size(); i++) {
            if (!m.vocab[i].empty())
                vocab_map[m.vocab[i]] = i;
            if ((int)m.vocab[i].size() > max_token_len)
                max_token_len = (int)m.vocab[i].size();
        }
    }

    // Convert text bytes to GPT-2 byte-encoded string
    const auto& enc = qwen_byte_encoder();
    std::string encoded;
    for (const uint8_t* p = (const uint8_t*)text; *p; p++) {
        int cp = enc[*p];
        if (cp < 0)
            continue;
        if (cp < 0x80) {
            encoded += (char)cp;
        } else if (cp < 0x800) {
            encoded += (char)(0xC0 | (cp >> 6));
            encoded += (char)(0x80 | (cp & 0x3F));
        } else {
            encoded += (char)(0xE0 | (cp >> 12));
            encoded += (char)(0x80 | ((cp >> 6) & 0x3F));
            encoded += (char)(0x80 | (cp & 0x3F));
        }
    }

    // Greedy longest match
    std::vector<int32_t> ids;
    size_t pos = 0;
    while (pos < encoded.size()) {
        int best_len = 0;
        int best_id = -1;
        int try_len = std::min(max_token_len, (int)(encoded.size() - pos));
        for (int len = try_len; len >= 1; len--) {
            auto it = vocab_map.find(encoded.substr(pos, len));
            if (it != vocab_map.end()) {
                best_len = len;
                best_id = it->second;
                break;
            }
        }
        if (best_id >= 0) {
            ids.push_back(best_id);
            pos += best_len;
        } else {
            pos++; // skip unknown byte
        }
    }
    return ids;
}

static std::vector<int32_t> tokenize_text_bpe_vocab_rank(const vibevoice_model& m, const std::string& text) {
    std::vector<int32_t> result;
    size_t i = 0;
    bool first = true;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n'))
            i++;
        if (i >= text.size())
            break;
        size_t j = i;
        while (j < text.size() && text[j] != ' ' && text[j] != '\t' && text[j] != '\n')
            j++;
        std::string word = text.substr(i, j - i);
        if (!first)
            word = std::string(" ") + word;
        first = false;
        word = core_bpe::bytes_to_unicode(word.data(), word.size());
        core_vibevoice_tts::bpe_one_vocab_rank(m.token_to_id, word, result);
        i = j;
    }
    return result;
}

// ── Gaussian noise ──────────────────────────────────────────────────────────

// Mersenne Twister MT19937 — matches PyTorch's torch.manual_seed()
struct mt19937_state {
    uint32_t mt[624];
    int mti;
};

static void mt19937_seed(mt19937_state& s, uint32_t seed) {
    s.mt[0] = seed;
    for (int i = 1; i < 624; i++)
        s.mt[i] = 1812433253u * (s.mt[i - 1] ^ (s.mt[i - 1] >> 30)) + (uint32_t)i;
    s.mti = 624;
}

static uint32_t mt19937_next(mt19937_state& s) {
    if (s.mti >= 624) {
        for (int i = 0; i < 624; i++) {
            uint32_t y = (s.mt[i] & 0x80000000u) | (s.mt[(i + 1) % 624] & 0x7FFFFFFFu);
            s.mt[i] = s.mt[(i + 397) % 624] ^ (y >> 1);
            if (y & 1)
                s.mt[i] ^= 0x9908B0DFu;
        }
        s.mti = 0;
    }
    uint32_t y = s.mt[s.mti++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9D2C5680u;
    y ^= (y << 15) & 0xEFC60000u;
    y ^= (y >> 18);
    return y;
}

// Generate standard normal (Gaussian) noise matching PyTorch's CPU
// torch.randn(float32, contiguous, numel >= 16) path.
//
// PyTorch first fills the tensor with uniform floats in [0, 1), using the low
// 24 bits from its MT19937 engine, then transforms every 16-float block:
//   out[0..7]  = sqrt(-2 log(1-u[0..7])) * cos(2*pi*u[8..15])
//   out[8..15] = sqrt(-2 log(1-u[0..7])) * sin(2*pi*u[8..15])
// This exact trajectory matters for VibeVoice TTS: different valid Gaussian
// generators land on different diffusion paths, and some paths create hot
// first-frame latents that decode as audible onset clicks.
static inline float mt_uniform_torch_float(mt19937_state& rng) {
    return (float)(mt19937_next(rng) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static void torch_normal_fill_16(float* data) {
    for (int j = 0; j < 8; j++) {
        const float u1 = 1.0f - data[j]; // [0, 1) -> (0, 1] for log.
        const float u2 = data[j + 8];
        const float radius = sqrtf(-2.0f * logf(u1));
        const float theta = 2.0f * (float)M_PI * u2;
        data[j] = radius * cosf(theta);
        data[j + 8] = radius * sinf(theta);
    }
}

static void fill_gaussian_noise(float* data, int n, mt19937_state& rng) {
    if (n <= 0)
        return;

    if (n < 16) {
        float tmp[16];
        for (int i = 0; i < 16; i++)
            tmp[i] = mt_uniform_torch_float(rng);
        torch_normal_fill_16(tmp);
        memcpy(data, tmp, (size_t)n * sizeof(float));
        return;
    }

    for (int i = 0; i < n; i++)
        data[i] = mt_uniform_torch_float(rng);

    int i = 0;
    for (; i <= n - 16; i += 16)
        torch_normal_fill_16(data + i);

    if (i < n) {
        // PyTorch recomputes the final overlapping block when numel is not a
        // multiple of 16. VibeVoice's vae_dim is currently 64, but keep the
        // helper faithful for other latent widths.
        float* tail = data + n - 16;
        for (int j = 0; j < 16; j++)
            tail[j] = mt_uniform_torch_float(rng);
        torch_normal_fill_16(tail);
    }
}

// Legacy overload for backward compatibility
static void fill_gaussian_noise(float* data, int n, uint32_t seed) {
    mt19937_state rng;
    mt19937_seed(rng, seed);
    fill_gaussian_noise(data, n, rng);
}

// Base VibeVoice samples both CFG rows before keeping the positive row:
// torch.randn(2, acoustic_vae_dim) in sample_speech_tokens. The unused
// negative row still advances the generator for the next speech frame.
static void fill_base_cfg_gaussian_noise(float* data, int n, mt19937_state& rng) {
    if (n <= 0)
        return;
    std::vector<float> paired((size_t)n * 2);
    fill_gaussian_noise(paired.data(), (int)paired.size(), rng);
    memcpy(data, paired.data(), (size_t)n * sizeof(float));
}

// Upstream's ASR path does NOT hand the acoustic encoder's mean to the
// connector — it SAMPLES the sigma-VAE posterior first
// (modeling_vibevoice_asr.py:
//     audio_tokens = encoder_output.sample(dist_type=std_dist_type)[0]
//  with std_dist_type='gaussian' and fix_std=0.5, i.e.
//     value = fix_std / 0.8                  -> 0.625
//     std   = randn(batch) * value           -> ONE scalar for the whole clip
//     x     = mean + std * randn_like(mean)
// ). 0xShug0/audio.cpp does the same, in
// sample_vibevoice_acoustic_latents_gaussian(). We have always used the mean,
// which is the std = 0 draw.
//
// Opt-in (CRISPASR_VIBEVOICE_ASR_SAMPLE=1), because it is a genuine divergence
// that fixes nothing measurable and costs determinism. Measured on the five
// Korean fixtures of #369 (bitnet embed-q8, CPU, default seed): four come back
// character-identical to the mean path, and the fifth (`flip-en`, already
// wrong) becomes a different wrong English sentence. Seeds 1 and 7 on that file
// give two further wrong English sentences. No file recovers its language cue,
// and no correct file is broken.
//
// Uses the same MT19937 as the TTS diffusion noise, so a given --seed
// reproduces its draw; the stream matches torch.manual_seed()'s, though the
// per-element consumption order is not claimed to be bit-identical to torch's
// randn_like.
static void vibevoice_sample_acoustic_posterior(std::vector<float>& at_mean, uint32_t seed, int verbosity) {
    if (at_mean.empty())
        return;
    const float fix_std = 0.5f; // acoustic_tokenizer_config.fix_std
    mt19937_state rng;
    mt19937_seed(rng, seed ? seed : 42u);
    float scalar_std = 0.0f;
    fill_gaussian_noise(&scalar_std, 1, rng);
    scalar_std *= fix_std / 0.8f;
    std::vector<float> noise(at_mean.size());
    fill_gaussian_noise(noise.data(), (int)noise.size(), rng);
    for (size_t i = 0; i < at_mean.size(); i++)
        at_mean[i] += scalar_std * noise[i];
    if (verbosity >= 1)
        fprintf(stderr, "vibevoice: acoustic posterior sampled (std=%.4f, seed=%u)\n", scalar_std, seed ? seed : 42u);
}

// ── Sinusoidal timestep embedding ───────────────────────────────────────────

static void compute_sinusoidal_embed(float t, float* out, int dim) {
    int half = dim / 2;
    for (int i = 0; i < half; i++) {
        float freq = expf(-logf(10000.0f) * (float)i / (float)half);
        float arg = t * freq;
        out[i] = cosf(arg);
        out[half + i] = sinf(arg);
    }
}

// ── DDIM scheduler ──────────────────────────────────────────────────────────

struct ddim_schedule {
    int num_train_steps;
    int num_inference_steps;
    std::vector<float> alphas_cumprod;
    std::vector<int> timesteps;
};

static ddim_schedule make_ddim_schedule(int num_inference_steps) {
    ddim_schedule s;
    s.num_train_steps = 1000;
    s.num_inference_steps = num_inference_steps;

    // Cosine beta schedule with beta clipping (matching diffusers DPMSolverMultistepScheduler).
    // beta_t = min(1 - alpha_bar(t+1)/alpha_bar(t), 0.999)
    // alpha_bar(t) = cos²((t/T + s) / (1+s) * π/2) where s=0.008
    float offset = 0.008f;
    s.alphas_cumprod.resize(s.num_train_steps);
    auto alpha_bar = [&](float t) -> float {
        float frac = (t + offset) / (1.0f + offset);
        float val = cosf(frac * (float)M_PI * 0.5f);
        return val * val;
    };
    float a_prod = 1.0f;
    for (int i = 0; i < s.num_train_steps; i++) {
        float t1 = (float)i / (float)s.num_train_steps;
        float t2 = (float)(i + 1) / (float)s.num_train_steps;
        float beta = 1.0f - alpha_bar(t2) / alpha_bar(t1);
        if (beta > 0.999f)
            beta = 0.999f; // critical: clip beta
        a_prod *= (1.0f - beta);
        s.alphas_cumprod[i] = a_prod;
    }

    // Match diffusers DPMSolverMultistepScheduler.set_timesteps with
    // timestep_spacing="linspace" (the default the official model uses):
    //   ts = linspace(0, num_train_steps - 1, num_inference_steps + 1).round()[::-1][:-1]
    // For 20 steps over 1000 this produces [999, 949, 899, ..., 50] — note the LAST
    // timestep is 50, NOT 0. The final cleanup to t=0 is implicit via the appended
    // sigma=0 (final_sigmas_type="zero"); see dpm_first_order_update for that path.
    s.timesteps.resize(num_inference_steps);
    for (int i = 0; i < num_inference_steps; i++) {
        s.timesteps[i] =
            (int)roundf((float)(s.num_train_steps - 1) * (float)(num_inference_steps - i) / (float)num_inference_steps);
    }

    return s;
}

// Convert v-prediction to x0 prediction (sample prediction)
static void v_to_x0(const float* x_t, const float* v, float* x0, int n, float alpha_t) {
    float sa = sqrtf(alpha_t);
    float s1ma = sqrtf(1.0f - alpha_t);
    for (int i = 0; i < n; i++)
        x0[i] = sa * x_t[i] - s1ma * v[i];
}

// DPM-Solver++ 1st order update.
// Uses diffusers convention: alpha_t = sqrt(alpha_prod_t), sigma_t = sqrt(1 - alpha_prod_t).
static void dpm_first_order(const ddim_schedule& sched, int step_idx, float* x, const float* x0_pred, int n) {
    int t = sched.timesteps[step_idx];
    int t_prev = (step_idx + 1 < sched.num_inference_steps) ? sched.timesteps[step_idx + 1] : -1;
    float sigma_t = sqrtf(1.0f - sched.alphas_cumprod[t]);
    float sigma_prev = (t_prev >= 0) ? sqrtf(1.0f - sched.alphas_cumprod[t_prev]) : 0.0f;
    float alpha_t = sqrtf(sched.alphas_cumprod[t]);
    float alpha_prev = (t_prev >= 0) ? sqrtf(sched.alphas_cumprod[t_prev]) : 1.0f;
    float lambda_t = logf(alpha_t / sigma_t);
    float lambda_prev = (t_prev >= 0) ? logf(alpha_prev / sigma_prev) : 20.0f;
    float h = lambda_prev - lambda_t;
    // DPM-Solver++: x_{s} = (sigma_s/sigma_t)*x_t - alpha_s*(exp(-h)-1)*x0
    for (int i = 0; i < n; i++)
        x[i] = (sigma_prev / sigma_t) * x[i] - alpha_prev * (expf(-h) - 1.0f) * x0_pred[i];
}

// DPM-Solver++ 2nd order midpoint update.
static void dpm_second_order(const ddim_schedule& sched, int step_idx, float* x, const float* x0_cur,
                             const float* x0_prev, int prev_step_idx, int n) {
    int t = sched.timesteps[step_idx];
    int t_prev = (step_idx + 1 < sched.num_inference_steps) ? sched.timesteps[step_idx + 1] : -1;
    int s = sched.timesteps[prev_step_idx];
    float sigma_t = sqrtf(1.0f - sched.alphas_cumprod[t]);
    float sigma_s = sqrtf(1.0f - sched.alphas_cumprod[s]);
    float sigma_prev = (t_prev >= 0) ? sqrtf(1.0f - sched.alphas_cumprod[t_prev]) : 0.0f;
    float alpha_t = sqrtf(sched.alphas_cumprod[t]);
    float alpha_s = sqrtf(sched.alphas_cumprod[s]);
    float alpha_prev = (t_prev >= 0) ? sqrtf(sched.alphas_cumprod[t_prev]) : 1.0f;
    float lambda_t = logf(alpha_t / sigma_t);                                  // current (source)
    float lambda_s = logf(alpha_s / sigma_s);                                  // previous step
    float lambda_prev = (t_prev >= 0) ? logf(alpha_prev / sigma_prev) : 20.0f; // target
    float h = lambda_prev - lambda_t;                                          // h = lambda_target - lambda_current
    float h_0 = lambda_t - lambda_s;                                           // h_0 = lambda_current - lambda_previous
    float r = h_0 / h;                                                         // r0 = h_0 / h (positive)
    float eh = expf(-h) - 1.0f;
    for (int i = 0; i < n; i++) {
        float D0 = x0_cur[i];
        float D1 = (1.0f / r) * (x0_cur[i] - x0_prev[i]);
        // midpoint: x = ratio*x - alpha*(exp(-h)-1)*D0 - 0.5*alpha*(exp(-h)-1)*D1
        x[i] = (sigma_prev / sigma_t) * x[i] - alpha_prev * eh * D0 - 0.5f * alpha_prev * eh * D1;
    }
}

// ── Build prediction head graph ─────────────────────────────────────────────

// One denoising step, batched over n_frames.
// Inputs: noisy [vae_dim, n_frames], t_sinusoidal [256], condition [d_lm, n_frames]
// Output: predicted_eps [vae_dim, n_frames]
// Forward declaration
static ggml_cgraph* build_pred_head_graph_impl(vibevoice_context* ctx, int n_frames, std::vector<uint8_t>& meta_buf);

// True when the active backend is Metal — used to skip optimisations
// that rely on graph reuse across ggml_backend_sched_reset(), which is
// currently broken on the Metal scheduler (see get_pred_head_graph).
//
// Metal devices register with names like "MTL0", "MTL1" — not "Metal".
// Match the "MTL" prefix; CPU is "CPU", CUDA is "CUDA0", Vulkan is
// "Vulkan0", so this is unambiguous.
static bool backend_is_metal(ggml_backend_t b) {
    if (!b)
        return false;
    const char* name = ggml_backend_name(b);
    return name && std::strncmp(name, "MTL", 3) == 0;
}

static bool backend_is_vulkan(ggml_backend_t b) {
    if (!b)
        return false;
    const char* name = ggml_backend_name(b);
    return name && std::strncmp(name, "Vulkan", 6) == 0;
}

// Issue #52 (geneing): some Vulkan devices have lower
// `maxComputeWorkGroupCount` limits than the σ-VAE decoder's largest
// dispatches need (the 6-stage transposed-conv stack with 3200x
// upsample produces wg counts that exceed ~1024 on Intel Arc / Iris
// iGPUs after ~180 frames of input). NVIDIA RTX 4060 has 65535 and
// works. Detect by device name — Intel integrated GPUs tend to surface
// as "Intel(R) Arc(TM) Graphics", "Intel(R) Iris(R) Xe Graphics",
// "Intel(R) UHD Graphics", etc. False positives are fine: the worst
// case is "we run VAE on CPU when GPU would have worked", which is
// the same fall-back path Metal already uses for Apple's GPU
// watchdog.
static bool backend_is_vulkan_intel_igpu(ggml_backend_t b) {
    if (!backend_is_vulkan(b))
        return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(b);
    if (!dev)
        return false;
    // #418: the device NAME for Vulkan is the registry label ("Vulkan0");
    // the marketing string that carries "Intel"/"llvmpipe" is the
    // DESCRIPTION. Matching the name silently disabled this #52 fallback
    // when ggml split the two — check both so a future swap cannot break it
    // again.
    // Match any low-workgroup-limit device (Intel iGPU/dGPU, llvmpipe) —
    // shared table with the #418 encoder policy. Discrete Intel Arc dGPUs
    // (Alchemist/Battlemage) also match: #418 confirmed the same 65535
    // maxComputeWorkGroupCount on a B580, so conservative is correct.
    return vibevoice_policy::low_workgroup_limit_device(ggml_backend_dev_description(dev)) ||
           vibevoice_policy::low_workgroup_limit_device(ggml_backend_dev_name(dev));
}

// Centralised decision for whether the σ-VAE decoder graph should run
// on CPU instead of the active backend. Used by both the realtime and
// the non-realtime TTS paths. See call sites for the per-backend
// rationale.
//
//   VIBEVOICE_VAE_BACKEND=cpu  → always CPU
//   VIBEVOICE_VAE_BACKEND=gpu  → always GPU (even if known to fail)
//   VIBEVOICE_VAE_BACKEND=auto (default) → CPU on Metal + Vulkan-Intel
static bool vibevoice_vae_should_use_cpu(ggml_backend_t backend, ggml_backend_t backend_cpu) {
    if (!backend_cpu)
        return false; // no CPU backend wired — can't fallback
    const char* env = crispasr_env::get("CRISPASR_VIBEVOICE_VAE_BACKEND");
    if (env && std::strcmp(env, "cpu") == 0)
        return true;
    if (env && std::strcmp(env, "gpu") == 0)
        return false;
    // auto / unset: fallback for backends with known issues running the
    // 7-stage σ-VAE decoder graph as a single command buffer.
    return backend_is_metal(backend) || backend_is_vulkan_intel_igpu(backend);
}

// Whether the TTS LM attention uses fused flash-attention (`ggml_flash_attn_ext`).
//
// Default: true (fused, fastest). Set VIBEVOICE_TTS_FLASH_ATTN=0 to fall back to
// an explicit softmax(QKᵀ)·V attention instead. Motivation (issue #171): the
// fused FA path on some Vulkan drivers — notably AMD RDNA4 (RX 9700 XT) via the
// coopmat2 flash-attention shader — produces numerically-wrong hidden states.
// That makes the binary EOS classifier misfire, so the model over-generates and
// the speech rambles, repeats, or mixes voices. Metal/CUDA and Vulkan drivers
// without coopmat2 (e.g. MoltenVK) are unaffected. The explicit path is bit-for-
// bit equivalent in exact arithmetic and avoids the FA shader entirely; the TTS
// attention tensors are tiny (T ≤ 6) so the fusion speedup is negligible here.
//
// This isolates the LM attention only. The σ-VAE decoder has no attention (pure
// conv/col2im), so VIBEVOICE_VAE_BACKEND={cpu,gpu} independently isolates that
// half of the graph — together the two knobs bisect the TTS compute on a GPU.
static bool vibevoice_tts_use_flash_attn() {
    static const bool v = []() {
        const char* e = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_FLASH_ATTN");
        return !(e && (e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' || e[0] == 'F'));
    }();
    return v;
}

// Scaled dot-product attention for the VibeVoice TTS LM, GQA-aware.
//   Q:    [head_dim, T,  n_head]      (already permuted + contiguous)
//   K, V: [head_dim, Lk, n_kv_head]   (contiguous; n_head % n_kv_head == 0)
//   mask: [Lk, T] additive (F16/F32), -inf above the causal diagonal
// Returns the attention output with the same element layout as
// `ggml_flash_attn_ext` after `ggml_reshape_2d(out, n_head*head_dim, T)`, so
// callers keep their existing reshape unchanged. See vibevoice_tts_use_flash_attn().
static ggml_tensor* vibevoice_sdpa(ggml_context* ctx, ggml_tensor* Q, ggml_tensor* K, ggml_tensor* V, ggml_tensor* mask,
                                   float scale, bool use_flash) {
    if (use_flash)
        return ggml_flash_attn_ext(ctx, Q, K, V, mask, scale, 0.0f, 0.0f);

    const int64_t hd = Q->ne[0];
    const int64_t T = Q->ne[1];
    const int64_t nh = Q->ne[2];
    // KQ = Kᵀ·Q with GQA broadcast over heads → [Lk, T, n_head]
    ggml_tensor* kq = ggml_mul_mat(ctx, K, Q);
    // softmax over Lk with the scale and additive causal mask folded in
    kq = ggml_soft_max_ext(ctx, kq, mask, scale, 0.0f);
    // KQV = Vᵀ·softmax → [head_dim, T, n_head]
    ggml_tensor* v_t = ggml_cont(ctx, ggml_transpose(ctx, V)); // [Lk, head_dim, n_kv_head]
    ggml_tensor* kqv = ggml_mul_mat(ctx, v_t, kq);             // [head_dim, T, n_head]
    // → [head_dim, n_head, T] → [n_head*head_dim, T] (matches flash_attn_ext output)
    kqv = ggml_permute(ctx, kqv, 0, 2, 1, 3);
    kqv = ggml_cont_2d(ctx, kqv, hd * nh, T);
    return kqv;
}

// Vulkan hits the same `GGML_ASSERT(src_backend_id != -1)` failure as Metal
// when the cached pred-head graph is reused across `sched_reset()` — see
// issue #47 (geneing). Both schedulers rebuild the view→buffer-id mapping
// on reset and lose track of view tensors created against the previous
// build. Fall back to rebuild-each-call for the affected backends.
//
// CUDA almost certainly has the same bug by construction — it's a
// multi-backend scheduler with the same view→buffer-id-on-reset
// behaviour — even though no CUDA user has reported the assert yet.
// We're defensively in the bypass list. The original commit `e586f5e`
// claimed ~30% per-synthesis savings on "CPU/CUDA/Vulkan"; Vulkan was
// just disproven (issue #47), so the CUDA half of that claim is now
// also presumed untested. Better to give up the speculative speedup
// than ship a known-pattern crash to CUDA users.
//
// SYCL / HIP / ROCm: not in the list yet because their scheduler
// integration is less battle-tested in this repo. Add the prefix here
// if a report comes in (or if a kernel maintainer audits the
// upstream sched.cpp `src_backend_id` reset path and confirms the
// shape).
//
// Escape hatch: `CRISPASR_VIBEVOICE_REUSE_PRED_GRAPH=1` forces the
// cache-reuse fast path regardless of backend. Use this to A/B-test
// whether the upstream scheduler bug has been fixed for a given GPU
// backend, or to benchmark the cache-reuse savings on a known-good
// backend. Default off → safe path on all GPU backends.
static bool backend_needs_fresh_pred_graph(ggml_backend_t b) {
    if (!b)
        return false;
    const char* override_str = std::getenv("CRISPASR_VIBEVOICE_REUSE_PRED_GRAPH");
    if (override_str && (override_str[0] == '1' || override_str[0] == 't' || override_str[0] == 'T'))
        return false;
    // =0 forces rebuild-each-call even on CPU — the other half of the A/B:
    // measures what the pred-graph cache is actually worth on a backend
    // where it is on by default.
    if (override_str && (override_str[0] == '0' || override_str[0] == 'f' || override_str[0] == 'F'))
        return true;
    const char* name = ggml_backend_name(b);
    if (!name)
        return false;
    return std::strncmp(name, "MTL", 3) == 0       // Metal (commit e586f5e)
           || std::strncmp(name, "Vulkan", 6) == 0 // Vulkan (issue #47)
           || std::strncmp(name, "CUDA", 4) == 0;  // CUDA (defensive, untested in this state)
}

// Get or build the cached prediction head graph.
// The graph structure is the same for a given n_frames — only input
// tensor data changes. Building once and reusing with
// ggml_backend_sched_reset saves ~30% per synthesis on CPU/CUDA.
//
// Metal + Vulkan exception: after ggml_backend_sched_reset(), reusing the
// same graph fires GGML_ASSERT(src_backend_id != -1) inside
// ggml_backend_sched_split_graph — some tensor view's buffer-id linkage
// doesn't survive the reset on those schedulers. Reproducible with the
// streaming Q4_0 we built locally AND with the canonical Q4_K from
// cstr/VibeVoice-7B-GGUF, so it's the cache + scheduler interaction, not
// the model file. For these backends we fall back to rebuild-each-call
// (matches what build_decoder_graph does) — a few percent slower per
// diffusion sub-step but TTS actually runs.
//
// The proper long-term fix is upstream ggml — make the scheduler's
// view-tensor backend mapping survive sched_reset() — at which point
// this branch can collapse back to always-cache.
static ggml_cgraph* get_pred_head_graph(vibevoice_context* ctx, int n_frames) {
    const bool reuse_ok = !backend_needs_fresh_pred_graph(ctx->backend);

    if (reuse_ok && ctx->pred_graph && ctx->pred_graph_n_frames == n_frames)
        return ctx->pred_graph;

    if (ctx->pred_graph_ctx) {
        ggml_free(ctx->pred_graph_ctx);
        ctx->pred_graph_ctx = nullptr;
        ctx->pred_graph = nullptr;
    }

    // On Metal: build fresh into the SHARED compute_meta buffer (same as
    // every other builder that survives sched_reset on Metal — run_dec,
    // run_connector_stage, build_decoder_graph). Avoids the
    // src_backend_id=-1 assert that fires when sched_reset+alloc_graph
    // operate on a graph that lives in its own dedicated buffer.
    //
    // On CPU/CUDA the dedicated pred_graph_meta keeps the graph cached
    // across diffusion sub-steps — saves ~25% per synthesis.
    std::vector<uint8_t>* meta = reuse_ok ? &ctx->pred_graph_meta : &ctx->compute_meta;
    if (reuse_ok && meta->empty())
        meta->resize(ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(4096, false));

    ctx->pred_graph = build_pred_head_graph_impl(ctx, n_frames, *meta);
    ctx->pred_graph_n_frames = n_frames;
    return ctx->pred_graph;
}

// Scheduler the pred-head graph must run on. When the graph is CACHED
// across DPM steps (reuse_ok — CPU today), it needs a private scheduler:
// on a shared one, any other graph that grows the gallocr (e.g. a text
// window's LM step at a deeper n_past) frees the compute buffer the cached
// graph's tensors still point into, and the next sched_alloc_graph reads
// the freed ggml_backend_buffer inside split_graph — the issue #171 CPU
// segfault (ASan: heap-use-after-free in sched_backend_from_buffer).
// When the graph is rebuilt each call (Metal/Vulkan/CUDA bypass), the
// shared ctx->sched is safe and keeps the historical behavior.
// CRISPASR_VIBEVOICE_PRED_SCHED=0 forces the old shared-sched behavior
// (regression-bisection escape hatch; reintroduces the UAF when cached).
static ggml_backend_sched_t get_pred_head_sched(vibevoice_context* ctx) {
    const bool reuse_ok = !backend_needs_fresh_pred_graph(ctx->backend);
    const char* env = std::getenv("CRISPASR_VIBEVOICE_PRED_SCHED");
    if (!reuse_ok || (env && env[0] == '0'))
        return ctx->sched;
    if (!ctx->pred_sched) {
        ggml_backend_t backends[2] = {ctx->backend, ctx->backend_cpu};
        int n_be = (ctx->backend && ctx->backend != ctx->backend_cpu) ? 2 : 1;
        ctx->pred_sched = ggml_backend_sched_new(backends, nullptr, n_be, 8192, false, false);
    }
    return ctx->pred_sched ? ctx->pred_sched : ctx->sched;
}

static ggml_cgraph* build_pred_head_graph_impl(vibevoice_context* ctx, int n_frames, std::vector<uint8_t>& meta_buf) {
    auto& hp = ctx->model.hp;
    auto& ts = ctx->model.tensors;
    auto G = [&](const std::string& name) -> ggml_tensor* {
        auto it = ts.find(name);
        return it != ts.end() ? it->second : nullptr;
    };

    int vae_dim = hp.vae_dim_acoustic;
    int d_lm = hp.d_lm;

    size_t mem = meta_buf.size();
    ggml_init_params ip = {mem, meta_buf.data(), true};
    ctx->pred_graph_ctx = ggml_init(ip);
    ggml_context* ctx0 = ctx->pred_graph_ctx;
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 4096, false);

    // Rest of the graph building follows below...
    // (The old build_pred_head_graph body, minus the first few lines)

    ggml_tensor* noisy = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, vae_dim, n_frames);
    ggml_set_name(noisy, "pred_noisy");
    ggml_set_input(noisy);

    ggml_tensor* t_sin = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 256);
    ggml_set_name(t_sin, "pred_t_sin");
    ggml_set_input(t_sin);

    ggml_tensor* condition = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d_lm, n_frames);
    ggml_set_name(condition, "pred_condition");
    ggml_set_input(condition);

    // Time embedding MLP
    ggml_tensor* t_emb = ggml_mul_mat(ctx0, G("pred.t_emb.0.weight"), t_sin);
    t_emb = ggml_silu(ctx0, t_emb);
    t_emb = ggml_mul_mat(ctx0, G("pred.t_emb.2.weight"), t_emb);

    ggml_tensor* x = ggml_mul_mat(ctx0, G("pred.noisy_proj.weight"), noisy);
    ggml_tensor* cond = ggml_mul_mat(ctx0, G("pred.cond.weight"), condition);
    ggml_tensor* c = ggml_add(ctx0, cond, t_emb);

    for (int i = 0; i < 4; i++) {
        char base[64];
        snprintf(base, sizeof(base), "pred.layers.%d", i);
        ggml_tensor* c_silu = ggml_silu(ctx0, c);
        ggml_tensor* adaln_out = ggml_mul_mat(ctx0, G(std::string(base) + ".adaln.weight"), c_silu);
        size_t nb1 = adaln_out->nb[1];
        // ggml_cont: the views are non-contiguous (ne0 < nb1/sizeof) which
        // causes segfaults on Vulkan/RDNA4 when used in ggml_mul/ggml_add
        // (issue #184). The tensors are tiny ([d_lm, n_frames]) so the
        // copy overhead is negligible.
        ggml_tensor* shift = ggml_cont(ctx0, ggml_view_2d(ctx0, adaln_out, d_lm, n_frames, nb1, 0));
        ggml_tensor* scale =
            ggml_cont(ctx0, ggml_view_2d(ctx0, adaln_out, d_lm, n_frames, nb1, (size_t)d_lm * sizeof(float)));
        ggml_tensor* gate =
            ggml_cont(ctx0, ggml_view_2d(ctx0, adaln_out, d_lm, n_frames, nb1, (size_t)2 * d_lm * sizeof(float)));
        ggml_tensor* h = ggml_rms_norm(ctx0, x, 1e-5f);
        h = ggml_mul(ctx0, h, G(std::string(base) + ".norm.weight"));
        ggml_tensor* h_scaled = ggml_mul(ctx0, h, scale);
        h = ggml_add(ctx0, h, h_scaled);
        h = ggml_add(ctx0, h, shift);
        h = core_ffn::swiglu(ctx0, h, G(std::string(base) + ".ffn.gate_proj.weight"),
                             G(std::string(base) + ".ffn.up_proj.weight"),
                             G(std::string(base) + ".ffn.down_proj.weight"));
        h = ggml_mul(ctx0, h, gate);
        x = ggml_add(ctx0, x, h);
    }

    {
        ggml_tensor* c_silu_f = ggml_silu(ctx0, c);
        ggml_tensor* adaln_out = ggml_mul_mat(ctx0, G("pred.final.adaln.weight"), c_silu_f);
        size_t nb1_f = adaln_out->nb[1];
        ggml_tensor* shift = ggml_cont(ctx0, ggml_view_2d(ctx0, adaln_out, d_lm, n_frames, nb1_f, 0));
        ggml_tensor* scale =
            ggml_cont(ctx0, ggml_view_2d(ctx0, adaln_out, d_lm, n_frames, nb1_f, (size_t)d_lm * sizeof(float)));
        ggml_tensor* h = ggml_rms_norm(ctx0, x, 1e-5f);
        ggml_tensor* h_scaled = ggml_mul(ctx0, h, scale);
        h = ggml_add(ctx0, h, h_scaled);
        h = ggml_add(ctx0, h, shift);
        ggml_tensor* output = ggml_mul_mat(ctx0, G("pred.final.linear.weight"), h);
        ggml_set_name(output, "pred_output");
        ggml_set_output(output);
        ggml_build_forward_expand(gf, output);
    }

    ctx->byte_weights.apply(gf);
    return gf;
}

// Original function signature preserved for backward compatibility
static ggml_cgraph* build_pred_head_graph(vibevoice_context* ctx, int n_frames) {
    auto& hp = ctx->model.hp;
    auto& ts = ctx->model.tensors;
    auto G = [&](const std::string& name) -> ggml_tensor* {
        auto it = ts.find(name);
        return it != ts.end() ? it->second : nullptr;
    };

    int vae_dim = hp.vae_dim_acoustic;
    int d_lm = hp.d_lm;

    size_t mem = ctx->compute_meta.size();
    ggml_init_params ip = {mem, ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    const ggml_context_ptr ctx0_owner(ctx0);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 4096, false);

    ggml_tensor* noisy = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, vae_dim, n_frames);
    ggml_set_name(noisy, "pred_noisy");
    ggml_set_input(noisy);

    ggml_tensor* t_sin = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 256);
    ggml_set_name(t_sin, "pred_t_sin");
    ggml_set_input(t_sin);

    ggml_tensor* condition = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d_lm, n_frames);
    ggml_set_name(condition, "pred_condition");
    ggml_set_input(condition);

    // Time embedding MLP: sinusoidal[256] → Linear → SiLU → Linear → [d_lm]
    ggml_tensor* t_emb = ggml_mul_mat(ctx0, G("pred.t_emb.0.weight"), t_sin);
    t_emb = ggml_silu(ctx0, t_emb);
    t_emb = ggml_mul_mat(ctx0, G("pred.t_emb.2.weight"), t_emb);

    // Project noisy input: [vae_dim, n_frames] → [d_lm, n_frames]
    ggml_tensor* x = ggml_mul_mat(ctx0, G("pred.noisy_proj.weight"), noisy);

    // Project condition: [d_lm, n_frames] → [d_lm, n_frames]
    ggml_tensor* cond = ggml_mul_mat(ctx0, G("pred.cond.weight"), condition);

    // Combined conditioning: c = cond_proj(condition) + t_embedder(timestep)
    // t_emb is [d_lm] (shared across frames), cond is [d_lm, n_frames]
    // t_emb broadcasts over n_frames dimension
    ggml_tensor* c = ggml_add(ctx0, cond, t_emb);

    // NOTE: x = noisy_proj only. Condition goes into AdaLN via c, NOT added to x.

    // 4 AdaLN + SwiGLU layers
    for (int i = 0; i < 4; i++) {
        char base[64];
        snprintf(base, sizeof(base), "pred.layers.%d", i);

        // AdaLN modulation: SiLU(c) → adaln.w → [3*d_lm, n_frames]
        ggml_tensor* c_silu = ggml_silu(ctx0, c);
        ggml_tensor* adaln_out = ggml_mul_mat(ctx0, G(std::string(base) + ".adaln.weight"), c_silu);
        // ggml_cont: non-contiguous views segfault on Vulkan/RDNA4 (issue #184).
        size_t nb1 = adaln_out->nb[1];
        ggml_tensor* shift = ggml_cont(ctx0, ggml_view_2d(ctx0, adaln_out, d_lm, n_frames, nb1, 0));
        ggml_tensor* scale =
            ggml_cont(ctx0, ggml_view_2d(ctx0, adaln_out, d_lm, n_frames, nb1, (size_t)d_lm * sizeof(float)));
        ggml_tensor* gate =
            ggml_cont(ctx0, ggml_view_2d(ctx0, adaln_out, d_lm, n_frames, nb1, (size_t)2 * d_lm * sizeof(float)));

        // RMSNorm + modulate: h = norm(x) * (1 + scale) + shift
        ggml_tensor* h = ggml_rms_norm(ctx0, x, 1e-6f);
        h = ggml_mul(ctx0, h, G(std::string(base) + ".norm.weight"));
        ggml_tensor* h_scaled = ggml_mul(ctx0, h, scale);
        h = ggml_add(ctx0, h, h_scaled);
        h = ggml_add(ctx0, h, shift);

        // SwiGLU FFN
        h = core_ffn::swiglu(ctx0, h, G(std::string(base) + ".ffn.gate_proj.weight"),
                             G(std::string(base) + ".ffn.up_proj.weight"),
                             G(std::string(base) + ".ffn.down_proj.weight"));

        // Gate (DiT-style, no sigmoid) — per-frame modulation
        h = ggml_mul(ctx0, h, gate);

        x = ggml_add(ctx0, x, h);
    }

    // Final layer: SiLU(c) → AdaLN → project to vae_dim
    {
        ggml_tensor* c_silu_f = ggml_silu(ctx0, c);
        ggml_tensor* adaln_out = ggml_mul_mat(ctx0, G("pred.final.adaln.weight"), c_silu_f);
        size_t nb1_f = adaln_out->nb[1];
        ggml_tensor* shift = ggml_cont(ctx0, ggml_view_2d(ctx0, adaln_out, d_lm, n_frames, nb1_f, 0));
        ggml_tensor* scale =
            ggml_cont(ctx0, ggml_view_2d(ctx0, adaln_out, d_lm, n_frames, nb1_f, (size_t)d_lm * sizeof(float)));

        ggml_tensor* h = ggml_rms_norm(ctx0, x, 1e-6f);
        ggml_tensor* h_scaled = ggml_mul(ctx0, h, scale);
        h = ggml_add(ctx0, h, h_scaled);
        h = ggml_add(ctx0, h, shift);

        ggml_tensor* output = ggml_mul_mat(ctx0, G("pred.final.linear.weight"), h);
        ggml_set_name(output, "pred_output");
        ggml_set_output(output);
        ggml_build_forward_expand(gf, output);
    }

    ctx->byte_weights.apply(gf);
    return gf;
}

// ── Transposed causal Conv1d ────────────────────────────────────────────────

// Causal transposed conv1d for decoder upsampling.
// Input/output in [C, T] format. Upsamples by 'stride'.
// Output trimmed to T_in * stride (removes K - stride from end).
static ggml_tensor* build_transposed_conv1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b,
                                            int stride, ggml_tensor* w_perm = nullptr,
                                            vibevoice_codec_stream* stream = nullptr) {
    if (stream) {
        // A transposed convolution can affect only ceil((K-stride)/stride)
        // preceding inputs. Start with the same empty history as upstream,
        // then crop the prepended outputs after the usual right trim.
        const int history = ((int)w->ne[0] - 1) / stride;
        const int current_time = (int)x->ne[1] * stride;
        x = stream->prepend(ctx, x, w, history, false);
        auto* full = build_transposed_conv1d(ctx, x, w, b, stride, w_perm);
        return ggml_cont(ctx, ggml_view_2d(ctx, full, full->ne[0], current_time, full->nb[1],
                                           (full->ne[1] - current_time) * full->nb[1]));
    }
    if (w_perm) {
        const int K = (int)w->ne[0];
        return core_convt::convt1d_decomp(ctx, x, w_perm, b, stride, K, /*crop_left=*/0,
                                          /*crop_right=*/K - stride);
    }

    int T_in = (int)x->ne[1];

    // Transpose to [T, C_in] for ggml conv ops
    x = ggml_cont(ctx, ggml_transpose(ctx, x));

    // ggml_conv_transpose_1d: a=[K, C_out, C_in], b=[T, C_in] → [T_out, C_out, 1, 1]
    x = ggml_conv_transpose_1d(ctx, w, x, stride, 0, 1);

    // Reshape 4D → 2D
    x = ggml_reshape_2d(ctx, x, x->ne[0], x->ne[1]);

    // Trim: raw output = (T_in-1)*stride + K, target = T_in*stride
    int K = (int)w->ne[0];
    int T_out_raw = (T_in - 1) * stride + K;
    int T_target = T_in * stride;
    if (T_out_raw > T_target) {
        int C_out = (int)x->ne[1];
        x = ggml_view_2d(ctx, x, T_target, C_out, x->nb[1], 0);
        x = ggml_cont(ctx, x);
    }

    // Transpose back to [C_out, T_out]
    x = ggml_cont(ctx, ggml_transpose(ctx, x));

    if (b)
        x = ggml_add(ctx, x, b);

    return x;
}

// ── Build σ-VAE decoder graph ───────────────────────────────────────────────

// Decode acoustic latents [vae_dim, T_frames] → audio [1, T_audio].
static ggml_cgraph* build_vae_decoder_graph(vibevoice_context* ctx, int n_frames,
                                            vibevoice_codec_stream* stream = nullptr,
                                            ggml_context** graph_context = nullptr) {
    auto& hp = ctx->model.hp;
    auto& ts = ctx->model.tensors;
    const bool dump_decoder = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_DUMP_DECODER") != nullptr;
    const bool cpu_ops = !stream && core_cpu_backend::is_cpu(ctx->backend);
    auto G = [&](const std::string& name) -> ggml_tensor* {
        auto it = ts.find(name);
        return it != ts.end() ? it->second : nullptr;
    };

    size_t mem = ctx->compute_meta.size();
    ggml_init_params ip = {mem, ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    const ggml_context_ptr ctx0_owner(graph_context ? nullptr : ctx0);
    if (graph_context)
        *graph_context = ctx0;
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 65536, false);

    ggml_tensor* inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.vae_dim_acoustic, n_frames);
    ggml_set_name(inp, "dec_latent");
    ggml_set_input(inp);

    ggml_tensor* h = inp;

    // Decoder depths = reversed encoder depths (e.g. [3,3,3,3,3,3,8] → [8,3,3,3,3,3,3])
    std::vector<int> depths(hp.encoder_depths.rbegin(), hp.encoder_depths.rend());
    // Upsample strides = encoder_ratios in original order [8,5,5,4,2,2]
    const auto& ratios = hp.encoder_ratios;

    // 1. Stem conv (us.0): Conv1d(vae_dim → C_max, K=7, stride=1)
    h = build_causal_conv1d(ctx0, h, G("at_dec.us.0.0.conv.weight"), G("at_dec.us.0.0.conv.bias"), 1, stream);
    if (dump_decoder) {
        ggml_set_name(h, "dec_stem");
        ggml_set_output(h);
    }

    // 2. Stage 0: ConvNeXt blocks at full channel width
    for (int bi = 0; bi < depths[0]; bi++) {
        char base[128];
        snprintf(base, sizeof(base), "at_dec.s.0.%d", bi);
        h = build_block1d(ctx0, h, G(std::string(base) + ".norm.weight"), G(std::string(base) + ".dw_conv.weight"),
                          G(std::string(base) + ".dw_conv.bias"), G(std::string(base) + ".gamma"),
                          G(std::string(base) + ".ffn_ln.weight"), G(std::string(base) + ".ffn.up.weight"),
                          G(std::string(base) + ".ffn.up.bias"), G(std::string(base) + ".ffn.down.weight"),
                          G(std::string(base) + ".ffn.down.bias"), G(std::string(base) + ".ffn_gamma"), stream,
                          cpu_ops);
    }
    if (dump_decoder) {
        ggml_set_name(h, "dec_stage0");
        ggml_set_output(h);
    }

    // 3. Stages 1-6: transposed conv upsample + ConvNeXt blocks
    int n_upsample_stages = (int)ratios.size(); // 6
    for (int si = 1; si <= n_upsample_stages; si++) {
        char wn[128], bn_str[128];
        snprintf(wn, sizeof(wn), "at_dec.us.%d.0.convtr.weight", si);
        snprintf(bn_str, sizeof(bn_str), "at_dec.us.%d.0.convtr.bias", si);
        int stride = ratios[si - 1];
        ggml_tensor* wp = (si - 1 < (int)ctx->dec_ups_w_perm.size()) ? ctx->dec_ups_w_perm[si - 1] : nullptr;
        h = build_transposed_conv1d(ctx0, h, G(wn), G(bn_str), stride, wp, stream);
        if (dump_decoder) {
            char nm[32];
            snprintf(nm, sizeof(nm), "dec_up%d", si);
            ggml_set_name(h, nm);
            ggml_set_output(h);
        }

        int n_blocks = (si < (int)depths.size()) ? depths[si] : 3;
        for (int bi = 0; bi < n_blocks; bi++) {
            char base[128];
            snprintf(base, sizeof(base), "at_dec.s.%d.%d", si, bi);
            h = build_block1d(ctx0, h, G(std::string(base) + ".norm.weight"), G(std::string(base) + ".dw_conv.weight"),
                              G(std::string(base) + ".dw_conv.bias"), G(std::string(base) + ".gamma"),
                              G(std::string(base) + ".ffn_ln.weight"), G(std::string(base) + ".ffn.up.weight"),
                              G(std::string(base) + ".ffn.up.bias"), G(std::string(base) + ".ffn.down.weight"),
                              G(std::string(base) + ".ffn.down.bias"), G(std::string(base) + ".ffn_gamma"), stream,
                              cpu_ops);
        }
        if (dump_decoder) {
            char nm[32];
            snprintf(nm, sizeof(nm), "dec_stage%d", si);
            ggml_set_name(h, nm);
            ggml_set_output(h);
        }
    }

    // 4. Head: Conv1d(32 → 1, K=7, stride=1) → mono audio
    h = build_causal_conv1d(ctx0, h, G("at_dec.head.weight"), G("at_dec.head.bias"), 1, stream);

    ggml_set_name(h, "dec_audio");
    ggml_set_output(h);
    ggml_build_forward_expand(gf, h);

    if (stream)
        stream->expand(gf);
    return gf;
}

// Decode one generated acoustic frame, preserving the causal histories, then
// encode its unmodified PCM into one semantic frame. The ASR encoder helper
// normalizes waveform loudness; upstream generated-audio feedback does not.
static std::vector<float> vibevoice_generated_semantic(vibevoice_context* ctx, const float* latent,
                                                       vibevoice_codec_stream& decoder,
                                                       vibevoice_codec_stream& semantic, std::vector<float>& pcm) {
    const auto& hp = ctx->model.hp;
    struct graph_owner {
        ggml_context* value = nullptr;
        ~graph_owner() {
            if (value)
                ggml_free(value);
        }
    } decoder_graph, semantic_graph;
    auto* gf = build_vae_decoder_graph(ctx, 1, &decoder, &decoder_graph.value);
    ggml_backend_sched_reset(ctx->sched);
    if (vibevoice_vae_should_use_cpu(ctx->backend, ctx->backend_cpu)) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i)
            ggml_backend_sched_set_tensor_backend(ctx->sched, ggml_graph_node(gf, i), ctx->backend_cpu);
    }
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
        return {};
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "dec_latent"), latent, 0,
                            (size_t)hp.vae_dim_acoustic * sizeof(float));
    decoder.set_inputs();
    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS)
        return {};
    auto* audio = ggml_graph_get_tensor(gf, "dec_audio");
    pcm.resize(ggml_nelements(audio));
    ggml_backend_tensor_get(audio, pcm.data(), 0, pcm.size() * sizeof(float));
    decoder.capture();

    gf = build_tokenizer_encoder_graph(ctx, "st_enc", (int)pcm.size(), &semantic, &semantic_graph.value);
    ggml_backend_sched_reset(ctx->sched);
    if (vibevoice_enc_should_use_cpu(ctx)) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i)
            ggml_backend_sched_set_tensor_backend(ctx->sched, ggml_graph_node(gf, i), ctx->backend_cpu);
    }
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
        return {};
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "audio_in"), pcm.data(), 0, pcm.size() * sizeof(float));
    semantic.set_inputs();
    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS)
        return {};
    auto* encoded = ggml_graph_get_tensor(gf, "encoder_out");
    if (encoded->ne[0] != hp.vae_dim_semantic || encoded->ne[1] != 1)
        return {};
    std::vector<float> features((size_t)hp.vae_dim_semantic);
    ggml_backend_tensor_get(encoded, features.data(), 0, features.size() * sizeof(float));
    semantic.capture();
    return features;
}

// ── LM hidden state extraction (no KV cache) ───────────────────────────────

// Run text through Qwen2 LM, return hidden states.
// If all_positions=false, returns last token only [d_lm].
// If all_positions=true, returns all tokens [n_tokens * d_lm].
// Single prefill pass with full self-attention (no KV cache needed).
// Run a Qwen2-style transformer prefill (no KV cache, full self-attention) on a stack of
// pre-computed embeddings. Used for the negative-path prefill recipe described in
// microsoft/VibeVoice modeling_vibevoice_streaming_inference.py:
//   neg_base_hidden  = run_qwen2_prefill_no_kv(ctx, embed(IMAGE_PAD), 1, "lm",     n_lm_layers, false)
//   neg_condition    = run_qwen2_prefill_no_kv(ctx, neg_base_hidden + type_text, 1, "tts_lm", tts_n_layers, true)
// Returns hidden states for the LAST token (or all tokens if all_positions=true).
static std::vector<float> run_qwen2_prefill_no_kv(vibevoice_context* ctx, const float* embeds_in, int n_tokens,
                                                  const char* prefix, int n_layers, bool has_final_norm,
                                                  bool all_positions) {
    auto& hp = ctx->model.hp;
    auto& ts = ctx->model.tensors;
    auto G = [&](const std::string& name) -> ggml_tensor* {
        auto it = ts.find(name);
        return it != ts.end() ? it->second : nullptr;
    };

    size_t mem = ctx->compute_meta.size();
    ggml_init_params ip = {mem, ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    const ggml_context_ptr ctx0_owner(ctx0);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 65536, false);

    ggml_tensor* emb_t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.d_lm, n_tokens);
    ggml_set_name(emb_t, "qpf_input");
    ggml_set_input(emb_t);

    ggml_tensor* positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(positions, "qpf_pos");
    ggml_set_input(positions);

    ggml_tensor* causal_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_tokens, n_tokens);
    ggml_set_name(causal_mask, "qpf_mask");
    ggml_set_input(causal_mask);

    ggml_tensor* cur = emb_t;
    for (int il = 0; il < n_layers; il++) {
        char p[64];
        snprintf(p, sizeof(p), "%s.layers.%d", prefix, il);
        ggml_tensor* residual = cur;
        cur = ggml_rms_norm(ctx0, cur, 1e-6f);
        cur = ggml_mul(ctx0, cur, G(std::string(p) + ".attn_ln.weight"));
        {
            ggml_tensor* Q = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.q_proj.weight"), cur);
            if (auto* qb = G(std::string(p) + ".attn.q_proj.bias"))
                Q = ggml_add(ctx0, Q, qb);
            ggml_tensor* K = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.k_proj.weight"), cur);
            if (auto* kb = G(std::string(p) + ".attn.k_proj.bias"))
                K = ggml_add(ctx0, K, kb);
            ggml_tensor* V = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.v_proj.weight"), cur);
            if (auto* vb = G(std::string(p) + ".attn.v_proj.bias"))
                V = ggml_add(ctx0, V, vb);
            Q = ggml_reshape_3d(ctx0, Q, hp.head_dim, hp.n_heads, n_tokens);
            K = ggml_reshape_3d(ctx0, K, hp.head_dim, hp.n_kv_heads, n_tokens);
            V = ggml_reshape_3d(ctx0, V, hp.head_dim, hp.n_kv_heads, n_tokens);
            Q = ggml_rope_ext(ctx0, Q, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f,
                              0.0f, 1.0f, 0.0f, 0.0f);
            K = ggml_rope_ext(ctx0, K, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f,
                              0.0f, 1.0f, 0.0f, 0.0f);
            Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));
            K = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));
            V = ggml_cont(ctx0, ggml_permute(ctx0, V, 0, 2, 1, 3));
            float scale = 1.0f / sqrtf((float)hp.head_dim);
            ggml_tensor* attn_out = vibevoice_sdpa(ctx0, Q, K, V, causal_mask, scale, vibevoice_tts_use_flash_attn());
            attn_out = ggml_reshape_2d(ctx0, attn_out, hp.d_lm, n_tokens);
            attn_out = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.o_proj.weight"), attn_out);
            cur = ggml_add(ctx0, residual, attn_out);
        }
        residual = cur;
        cur = ggml_rms_norm(ctx0, cur, 1e-6f);
        cur = ggml_mul(ctx0, cur, G(std::string(p) + ".ffn_ln.weight"));
        ggml_tensor* ffn =
            core_ffn::swiglu(ctx0, cur, G(std::string(p) + ".ffn.gate.weight"), G(std::string(p) + ".ffn.up.weight"),
                             G(std::string(p) + ".ffn.down.weight"));
        cur = ggml_add(ctx0, residual, ffn);
    }
    if (has_final_norm) {
        if (auto* nw = G(std::string(prefix) + ".norm.weight")) {
            cur = ggml_rms_norm(ctx0, cur, 1e-6f);
            cur = ggml_mul(ctx0, cur, nw);
        }
    }
    if (!all_positions)
        cur = ggml_view_1d(ctx0, cur, hp.d_lm, (size_t)(n_tokens - 1) * hp.d_lm * sizeof(float));
    ggml_set_name(cur, "qpf_hidden");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
        return {};
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "qpf_input"), embeds_in, 0,
                            (size_t)hp.d_lm * n_tokens * sizeof(float));
    std::vector<int32_t> pos(n_tokens);
    for (int i = 0; i < n_tokens; i++)
        pos[i] = i;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "qpf_pos"), pos.data(), 0, pos.size() * sizeof(int32_t));
    std::vector<ggml_fp16_t> mask((size_t)n_tokens * n_tokens, ggml_fp32_to_fp16(0.0f));
    ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
    for (int q = 0; q < n_tokens; q++)
        for (int k = q + 1; k < n_tokens; k++)
            mask[(size_t)q * n_tokens + k] = neg_inf;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "qpf_mask"), mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS)
        return {};
    int out_size = all_positions ? hp.d_lm * n_tokens : hp.d_lm;
    std::vector<float> out(out_size);
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "qpf_hidden"), out.data(), 0, (size_t)out_size * sizeof(float));
    return out;
}

static std::vector<float> run_lm_hidden_states(vibevoice_context* ctx, const int32_t* token_ids, int n_tokens,
                                               bool all_positions = false) {
    auto& hp = ctx->model.hp;
    auto& ts = ctx->model.tensors;
    auto G = [&](const std::string& name) -> ggml_tensor* {
        auto it = ts.find(name);
        return it != ts.end() ? it->second : nullptr;
    };

    auto embeds = run_token_embedding_lookup(ctx, token_ids, n_tokens);
    if ((int)embeds.size() != hp.d_lm * n_tokens)
        return {};

    size_t mem = ctx->compute_meta.size();
    ggml_init_params ip = {mem, ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    const ggml_context_ptr ctx0_owner(ctx0);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 65536, false);

    ggml_tensor* emb_t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.d_lm, n_tokens);
    ggml_set_name(emb_t, "tts_input");
    ggml_set_input(emb_t);

    ggml_tensor* positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(positions, "tts_pos");
    ggml_set_input(positions);

    ggml_tensor* causal_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_tokens, n_tokens);
    ggml_set_name(causal_mask, "tts_mask");
    ggml_set_input(causal_mask);

    ggml_tensor* cur = emb_t;

    for (int il = 0; il < hp.n_lm_layers; il++) {
        char p[64];
        snprintf(p, sizeof(p), "lm.layers.%d", il);
        ggml_tensor* residual = cur;

        // Pre-RMSNorm
        cur = ggml_rms_norm(ctx0, cur, 1e-6f);
        cur = ggml_mul(ctx0, cur, G(std::string(p) + ".attn_ln.weight"));

        // Self-attention (full, no KV cache)
        {
            ggml_tensor* Q = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.q_proj.weight"), cur);
            ggml_tensor* q_b = G(std::string(p) + ".attn.q_proj.bias");
            if (q_b)
                Q = ggml_add(ctx0, Q, q_b);

            ggml_tensor* K = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.k_proj.weight"), cur);
            ggml_tensor* k_b = G(std::string(p) + ".attn.k_proj.bias");
            if (k_b)
                K = ggml_add(ctx0, K, k_b);

            ggml_tensor* V = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.v_proj.weight"), cur);
            ggml_tensor* v_b = G(std::string(p) + ".attn.v_proj.bias");
            if (v_b)
                V = ggml_add(ctx0, V, v_b);

            Q = ggml_reshape_3d(ctx0, Q, hp.head_dim, hp.n_heads, n_tokens);
            K = ggml_reshape_3d(ctx0, K, hp.head_dim, hp.n_kv_heads, n_tokens);
            V = ggml_reshape_3d(ctx0, V, hp.head_dim, hp.n_kv_heads, n_tokens);

            Q = ggml_rope_ext(ctx0, Q, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f,
                              0.0f, 1.0f, 0.0f, 0.0f);
            K = ggml_rope_ext(ctx0, K, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f,
                              0.0f, 1.0f, 0.0f, 0.0f);

            // Permute for flash_attn_ext: [hd, T, n_heads]
            Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));
            K = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));
            V = ggml_cont(ctx0, ggml_permute(ctx0, V, 0, 2, 1, 3));

            float scale = 1.0f / sqrtf((float)hp.head_dim);
            ggml_tensor* attn_out = vibevoice_sdpa(ctx0, Q, K, V, causal_mask, scale, vibevoice_tts_use_flash_attn());
            attn_out = ggml_reshape_2d(ctx0, attn_out, hp.d_lm, n_tokens);
            attn_out = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.o_proj.weight"), attn_out);
            cur = ggml_add(ctx0, residual, attn_out);
        }

        // FFN: RMSNorm + SwiGLU
        residual = cur;
        cur = ggml_rms_norm(ctx0, cur, 1e-6f);
        cur = ggml_mul(ctx0, cur, G(std::string(p) + ".ffn_ln.weight"));
        ggml_tensor* ffn =
            core_ffn::swiglu(ctx0, cur, G(std::string(p) + ".ffn.gate.weight"), G(std::string(p) + ".ffn.up.weight"),
                             G(std::string(p) + ".ffn.down.weight"));
        cur = ggml_add(ctx0, residual, ffn);
    }

    // Final RMSNorm (no LM head — we want hidden states)
    // Realtime model's base LM (4 layers) has no final norm
    ggml_tensor* lm_norm_w = G("lm.norm.weight");
    if (lm_norm_w) {
        cur = ggml_rms_norm(ctx0, cur, 1e-6f);
        cur = ggml_mul(ctx0, cur, lm_norm_w);
    }

    // Return last token only, or all tokens
    if (!all_positions)
        cur = ggml_view_1d(ctx0, cur, hp.d_lm, (size_t)(n_tokens - 1) * hp.d_lm * sizeof(float));

    ggml_set_name(cur, "tts_hidden");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    // Run graph
    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
        return {};

    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "tts_input"), embeds.data(), 0, embeds.size() * sizeof(float));

    std::vector<int32_t> pos(n_tokens);
    for (int i = 0; i < n_tokens; i++)
        pos[i] = i;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "tts_pos"), pos.data(), 0, pos.size() * sizeof(int32_t));

    // Causal mask
    std::vector<ggml_fp16_t> mask((size_t)n_tokens * n_tokens, ggml_fp32_to_fp16(0.0f));
    ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
    for (int q = 0; q < n_tokens; q++)
        for (int k = q + 1; k < n_tokens; k++)
            mask[(size_t)q * n_tokens + k] = neg_inf;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "tts_mask"), mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS)
        return {};

    int out_size = all_positions ? hp.d_lm * n_tokens : hp.d_lm;
    std::vector<float> hidden(out_size);
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "tts_hidden"), hidden.data(), 0, out_size * sizeof(float));
    return hidden;
}

// ── vibevoice_load_voice ────────────────────────────────────────────────────

extern "C" int vibevoice_load_voice(struct vibevoice_context* ctx, const char* voice_path) {
    if (!ctx || !voice_path)
        return -1;

    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(voice_path, ctx->backend, "vibevoice-voice", wl)) {
        fprintf(stderr, "vibevoice: failed to load voice prompt '%s'\n", voice_path);
        return -1;
    }

    ctx->voice.ctx = wl.ctx;
    ctx->voice.buf = wl.buf;
    ctx->voice.tensors = wl.tensors;

    // Read metadata
    gguf_context* gctx = core_gguf::open_metadata(voice_path);
    if (gctx) {
        ctx->voice.lm_seq_len = core_gguf::kv_u32(gctx, "voice.lm.seq_len", 0);
        ctx->voice.tts_seq_len = core_gguf::kv_u32(gctx, "voice.tts_lm.seq_len", 0);
        ctx->voice.neg_lm_seq_len = core_gguf::kv_u32(gctx, "voice.neg_lm.seq_len", 0);
        ctx->voice.neg_tts_seq_len = core_gguf::kv_u32(gctx, "voice.neg_tts_lm.seq_len", 0);
        gguf_free(gctx);
    }

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "vibevoice: loaded voice prompt '%s' (%zu tensors, tts_seq=%d)\n", voice_path,
                ctx->voice.tensors.size(), ctx->voice.tts_seq_len);

    return 0;
}

// Cached base-model Qwen2 step, shared by both CFG histories. The negative
// history has its own KV tensors and positions; text/voice prompt KV stays positive.
static bool run_base_tts_decoder(vibevoice_context* ctx, const float* embeds, int n_tokens, int n_past,
                                 ggml_tensor* kv_k, ggml_tensor* kv_v, std::vector<float>& logits_out,
                                 std::vector<float>& hidden_out) {
    auto& hp = ctx->model.hp;
    const char* capture_dir = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_CAPTURE_FIRST_FRAME");
    const char* block_gate = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_CAPTURE_PREFILL_BLOCKS");
    const char* only_gate = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_CAPTURE_PREFILL_ONLY");
    const bool capture_blocks =
        capture_dir && capture_dir[0] &&
        ((block_gate && strcmp(block_gate, "1") == 0) || (only_gate && strcmp(only_gate, "1") == 0)) && n_past == 0 &&
        n_tokens > 1;
    size_t capture_row_bytes = 0;
    if (capture_blocks) {
        // Bound only preserved raw payload/readback. Graph scratch, weights and
        // allocator overhead are additional; this is not a GPU memory promise.
        if (n_tokens != 39 || hp.d_lm <= 0 || hp.d_lm > 8192 || hp.n_lm_layers <= 0 || hp.n_lm_layers > 128)
            return false;
        capture_row_bytes = (size_t)n_tokens * hp.d_lm * sizeof(float);
        if (capture_row_bytes * hp.n_lm_layers > (size_t)64 * 1024 * 1024)
            return false;
    }
    auto G = [&](const std::string& name) -> ggml_tensor* {
        auto it = ctx->model.tensors.find(name);
        return it != ctx->model.tensors.end() ? it->second : nullptr;
    };
    auto build_dec = [&](int n_tokens, int n_past) -> ggml_cgraph* {
        size_t mem = ctx->compute_meta.size();
        ggml_init_params ip = {mem, ctx->compute_meta.data(), true};
        ggml_context* ctx0 = ggml_init(ip);
        const ggml_context_ptr ctx0_owner(ctx0);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 65536, false);

        ggml_tensor* embeds = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.d_lm, n_tokens);
        ggml_set_name(embeds, "dec_input");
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

        ggml_tensor* cur = embeds;
        for (int il = 0; il < hp.n_lm_layers; il++) {
            char p[64];
            snprintf(p, sizeof(p), "lm.layers.%d", il);
            ggml_tensor* residual = cur;
            cur = ggml_rms_norm(ctx0, cur, 1e-6f);
            cur = ggml_mul(ctx0, cur, G(std::string(p) + ".attn_ln.weight"));
            {
                int T_cur = n_tokens, Lk = n_past + T_cur;
                ggml_tensor* Q = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.q_proj.weight"), cur);
                auto* qb = G(std::string(p) + ".attn.q_proj.bias");
                if (qb)
                    Q = ggml_add(ctx0, Q, qb);
                ggml_tensor* K = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.k_proj.weight"), cur);
                auto* kb = G(std::string(p) + ".attn.k_proj.bias");
                if (kb)
                    K = ggml_add(ctx0, K, kb);
                ggml_tensor* V = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.v_proj.weight"), cur);
                auto* vb = G(std::string(p) + ".attn.v_proj.bias");
                if (vb)
                    V = ggml_add(ctx0, V, vb);
                Q = ggml_reshape_3d(ctx0, Q, hp.head_dim, hp.n_heads, T_cur);
                K = ggml_reshape_3d(ctx0, K, hp.head_dim, hp.n_kv_heads, T_cur);
                V = ggml_reshape_3d(ctx0, V, hp.head_dim, hp.n_kv_heads, T_cur);
                Q = ggml_rope_ext(ctx0, Q, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f,
                                  0.0f, 1.0f, 0.0f, 0.0f);
                K = ggml_rope_ext(ctx0, K, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f,
                                  0.0f, 1.0f, 0.0f, 0.0f);
                ggml_tensor* Kp = ggml_permute(ctx0, K, 0, 2, 1, 3);
                ggml_tensor* Vp = ggml_permute(ctx0, V, 0, 2, 1, 3);
                auto* kv = ggml_view_4d(ctx0, kv_k, hp.head_dim, T_cur, hp.n_kv_heads, 1, kv_k->nb[1], kv_k->nb[2],
                                        kv_k->nb[3], (size_t)il * kv_k->nb[3] + (size_t)n_past * kv_k->nb[1]);
                auto* vv = ggml_view_4d(ctx0, kv_v, hp.head_dim, T_cur, hp.n_kv_heads, 1, kv_v->nb[1], kv_v->nb[2],
                                        kv_v->nb[3], (size_t)il * kv_v->nb[3] + (size_t)n_past * kv_v->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, Kp, kv));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, Vp, vv));
                auto* Kf = ggml_cont(ctx0, ggml_view_3d(ctx0, kv_k, hp.head_dim, Lk, hp.n_kv_heads, kv_k->nb[1],
                                                        kv_k->nb[2], (size_t)il * kv_k->nb[3]));
                auto* Vf = ggml_cont(ctx0, ggml_view_3d(ctx0, kv_v, hp.head_dim, Lk, hp.n_kv_heads, kv_v->nb[1],
                                                        kv_v->nb[2], (size_t)il * kv_v->nb[3]));
                Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));
                float scale = 1.0f / sqrtf((float)hp.head_dim);
                auto* attn = vibevoice_sdpa(ctx0, Q, Kf, Vf, causal_mask, scale, vibevoice_tts_use_flash_attn());
                attn = ggml_reshape_2d(ctx0, attn, hp.d_lm, T_cur);
                attn = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.o_proj.weight"), attn);
                cur = ggml_add(ctx0, residual, attn);
            }
            residual = cur;
            cur = ggml_rms_norm(ctx0, cur, 1e-6f);
            cur = ggml_mul(ctx0, cur, G(std::string(p) + ".ffn_ln.weight"));
            auto* ffn = core_ffn::swiglu(ctx0, cur, G(std::string(p) + ".ffn.gate.weight"),
                                         G(std::string(p) + ".ffn.up.weight"), G(std::string(p) + ".ffn.down.weight"));
            cur = ggml_add(ctx0, residual, ffn);
            if (capture_blocks) {
                char name[64];
                snprintf(name, sizeof(name), "tts_prefill_block_%03d", il);
                ggml_set_name(cur, name);
                ggml_set_output(cur);
            }
        }
        // Final norm
        cur = ggml_rms_norm(ctx0, cur, 1e-6f);
        ggml_tensor* norm_w = G("lm.norm.weight");
        if (norm_w)
            cur = ggml_mul(ctx0, cur, norm_w);

        // Output both hidden states AND logits
        // Hidden: last token, before LM head
        ggml_tensor* hidden = cur;
        if (n_tokens > 1)
            hidden = ggml_view_1d(ctx0, cur, hp.d_lm, (size_t)(n_tokens - 1) * hp.d_lm * sizeof(float));
        ggml_set_name(hidden, "hidden_out");
        ggml_set_output(hidden);

        // Logits: last token through LM head
        ggml_tensor* last = hidden;
        if (n_tokens > 1)
            last = ggml_reshape_2d(ctx0, last, hp.d_lm, 1);
        ggml_tensor* lm_head = G("lm_head.weight");
        if (!lm_head)
            lm_head = G("lm.tok_emb.weight");
        ggml_tensor* logits_out = ggml_mul_mat(ctx0, lm_head, last);
        ggml_set_name(logits_out, "logits");
        ggml_set_output(logits_out);

        ggml_build_forward_expand(gf, logits_out);
        return gf;
    };

    std::vector<int32_t> pos(n_tokens);
    for (int i = 0; i < n_tokens; i++)
        pos[i] = n_past + i;
    std::vector<ggml_fp16_t> mask;
    if (n_tokens > 1) {
        int Lk = n_past + n_tokens;
        mask.resize((size_t)n_tokens * Lk, ggml_fp32_to_fp16(0.0f));
        ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
        for (int q = 0; q < n_tokens; q++)
            for (int k = n_past + q + 1; k < Lk; k++)
                mask[(size_t)q * Lk + k] = neg_inf;
    }
    ggml_cgraph* gf = build_dec(n_tokens, n_past);
    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
        return false;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "dec_input"), embeds, 0,
                            (size_t)hp.d_lm * n_tokens * sizeof(float));
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "positions"), pos.data(), 0, pos.size() * sizeof(int32_t));
    if (n_tokens > 1)
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "causal_mask"), mask.data(), 0,
                                mask.size() * sizeof(ggml_fp16_t));
    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS)
        return false;

    if (capture_blocks) {
        std::vector<float> raw(capture_row_bytes / sizeof(float));
        for (int il = 0; il < hp.n_lm_layers; ++il) {
            char name[64];
            snprintf(name, sizeof(name), "tts_prefill_block_%03d", il);
            auto* tensor = ggml_graph_get_tensor(gf, name);
            if (!tensor || ggml_nbytes(tensor) != capture_row_bytes)
                return false;
            ggml_backend_tensor_get(tensor, raw.data(), 0, capture_row_bytes);
            vibevoice_dump_f32(capture_dir, name, raw.data(), raw.size());
        }
        int32_t dimensions[] = {hp.n_lm_layers, n_tokens, hp.d_lm};
        vibevoice_dump_i32(capture_dir, "tts_prefill_blocks_complete", dimensions, 3);
    }
    auto* lt = ggml_graph_get_tensor(gf, "logits");
    logits_out.resize((int)lt->ne[0]);
    ggml_backend_tensor_get(lt, logits_out.data(), 0, logits_out.size() * sizeof(float));
    hidden_out.resize(hp.d_lm);
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "hidden_out"), hidden_out.data(), 0, hp.d_lm * sizeof(float));
    return true;
}

// ── vibevoice_synthesize ────────────────────────────────────────────────────

extern "C" float* vibevoice_synthesize(struct vibevoice_context* ctx, const char* text, int* out_n_samples) {
    if (!ctx || !text || !text[0])
        return nullptr;

    // #589: the realtime model needs a voice prompt; without one it speaks an
    // unconditioned voice and garbles text ("quick brown farts" for "quick brown
    // fox" in an ASR roundtrip). Library callers keep working, but are told.
    if (vibevoice_is_realtime_tts(ctx) && ctx->voice.tts_seq_len == 0) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr, "vibevoice: warning: VibeVoice-Realtime has no voice prompt loaded "
                            "(vibevoice_load_voice / --voice <name>.gguf); output will be unreliable\n");
        }
    }

    auto& m = ctx->model;
    auto& hp = m.hp;
    auto G = [&](const std::string& name) -> ggml_tensor* {
        auto it = m.tensors.find(name);
        return it != m.tensors.end() ? it->second : nullptr;
    };

    // ASR checkpoints are trained to transcribe, even if decoder metadata is present.
    if (vibevoice_has_asr(ctx)) {
        fprintf(stderr, "vibevoice_synthesize: this is an ASR checkpoint and does not support TTS.\n"
                        "  Use a GGUF converted from a VibeVoice TTS checkpoint.\n");
        return nullptr;
    }

    // Check prerequisites
    if (!hp.has_decoder || !G("at_dec.head.weight")) {
        fprintf(stderr, "vibevoice_synthesize: model lacks decoder tensors (convert with --include-decoder)\n");
        return nullptr;
    }
    if (m.vocab.empty()) {
        fprintf(stderr, "vibevoice_synthesize: model lacks tokenizer (vocab empty)\n");
        return nullptr;
    }
    if (!G("pred.noisy_proj.weight")) {
        fprintf(stderr, "vibevoice_synthesize: model lacks prediction head tensors\n");
        return nullptr;
    }

    int verbosity = ctx->params.verbosity;
    int vae_dim = hp.vae_dim_acoustic;
    int d_lm = hp.d_lm;
    const char* dump_dir = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_DUMP");
    const char* capture_dir = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_CAPTURE_FIRST_FRAME");
    const char* prefill_only_gate = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_CAPTURE_PREFILL_ONLY");
    const bool prefill_only = capture_dir && capture_dir[0] && prefill_only_gate && strcmp(prefill_only_gate, "1") == 0;
    const auto tts_t0 = std::chrono::high_resolution_clock::now();

    // VibeVoice TTS hits Apple's GPU watchdog
    // (kIOGPUCommandBufferCallbackErrorImpactingInteractivity) on Metal
    // for both model paths, just at different stages:
    //   - 1.5B/7B base   → LM forward (Q4_K matmul) at frame ~10
    //   - Realtime 0.5B  → VAE decoder for the full latent sequence
    // Both stages submit a single Metal command buffer that holds the
    // GPU long enough for the system to abort the process. ASR works
    // fine on Metal because its hot-path graph is one big prefill, not
    // hundreds of small back-to-back submits, and the VAE decoder is
    // not used for ASR.
    //
    // Real fix needs ggml-metal: faster low-batch Q4_K matmul, or
    // command-buffer splitting in the scheduler. Until then bail with
    // an actionable message; CPU TTS works end-to-end (-ng).
    // Metal bail temporarily disabled for diagnostics — see if pred_head
    // shared-buffer fix unblocks the assert.

    // Detect model type: Realtime (has TTS LM) vs Base (single LM)
    bool is_base_model = (hp.tts_n_layers == 0);
    const int num_steps = core_vibevoice_tts::diffusion_steps(ctx->params.tts_steps);
    const float cfg_scale = core_vibevoice_tts::guidance_scale(is_base_model, ctx->params.cfg_scale,
                                                               crispasr_env::get("CRISPASR_VIBEVOICE_TTS_CFG_SCALE"));

    // 1. Tokenize text (append newline — VibeVoice TTS tokenizer does this)
    std::string text_with_nl = std::string(text) + "\n";
    std::vector<int32_t> text_ids;
    if (!m.token_to_id.empty()) {
        if (!m.merge_rank.empty())
            text_ids = core_bpe::tokenize_qwen_text(m.token_to_id, m.merge_rank, std::string(text));
        else
            text_ids = tokenize_text_bpe_vocab_rank(m, std::string(text));
        std::string nl = core_bpe::bytes_to_unicode("\n", 1);
        auto nl_it = m.token_to_id.find(nl);
        if (nl_it != m.token_to_id.end())
            text_ids.push_back(nl_it->second);
    } else {
        text_ids = tokenize_text_greedy(m, text_with_nl.c_str());
    }
    if (text_ids.empty()) {
        fprintf(stderr, "vibevoice TTS: tokenization produced no tokens\n");
        return nullptr;
    }

    if (verbosity >= 1)
        fprintf(stderr, "vibevoice TTS: %d tokens from %d chars (%s model)\n", (int)text_ids.size(), (int)strlen(text),
                is_base_model ? "1.5B/7B base" : "Realtime");

    // ── 1.5B/7B Base Model TTS Path ──
    // Single-LM autoregressive generation: the LM produces text + speech control tokens.
    // When it emits speech_diffusion_id, we run diffusion → audio.
    if (is_base_model) {
        // VibeVoice reuses Qwen2 vision tokens for speech:
        const int SPEECH_START = 151652;     // <|vision_start|>
        const int SPEECH_DIFFUSION = 151654; // <|vision_pad|> — triggers diffusion
        const int SPEECH_END = 151653;       // <|vision_end|>
        const int EOS_TOKEN = 151643;

        // Microsoft's _create_voice_prompt format (with voice ref):
        //   {sys} Voice input:\n Speaker 0:<speech_start>[embeds]<speech_end>\n Text input:\n Speaker 0: {text}\n
        std::string sys = " Transform the text provided by various speakers into speech output, utilizing the distinct "
                          "voice of each respective speaker.\n";
        std::string voice_prefix = " Voice input:\n Speaker 0:";
        std::string text_prefix = " Text input:\n";
        std::string speech_prefix = " Speech output:\n";

        auto encode_prompt = [&](const std::string& fragment) {
            return core_vibevoice_tts::tokenize(m.token_to_id, m.merge_rank, fragment);
        };
        auto sys_ids = encode_prompt(sys);
        auto vp_ids = encode_prompt(voice_prefix);
        auto nl_ids = encode_prompt("\n");
        // _parse_script strips the sentence and adds one separator space.
        // The processor encodes the section header and speaker line separately.
        auto tp_ids = encode_prompt(text_prefix);
        const auto speaker_ids = encode_prompt(core_vibevoice_tts::speaker_line(text));
        tp_ids.insert(tp_ids.end(), speaker_ids.begin(), speaker_ids.end());
        auto sp_ids = encode_prompt(speech_prefix);

        // If --voice provides a WAV file for the 1.5B model, encode it as voice reference
        // The voice embeds go between <speech_start> and <speech_end> in the voice section
        std::vector<float> voice_embeds;
        int n_voice_frames = 0;

        // Try loading voice audio from the voice GGUF path (reused as audio path for 1.5B)
        // For the Base models, --voice points to a reference .wav.
        // #299: the base model conditions on acoustic frames from a reference
        // WAV, NOT on a realtime voice pack's tts_lm KV cache. Always take the
        // WAV route for the base model even if a (realtime) pack happens to be
        // loaded — that pack is unusable here, and gating on tts_seq_len==0 would
        // otherwise suppress a perfectly good WAV reference.
        if (is_base_model || ctx->voice.tts_seq_len == 0) {
            const char* voice_wav = ctx->reference_wav_selected ? ctx->reference_wav.c_str()
                                                                : crispasr_env::get("CRISPASR_VIBEVOICE_VOICE_AUDIO");
            if (voice_wav && voice_wav[0]) {
                FILE* fv = fopen(voice_wav, "rb");
                std::vector<float> ref_pcm;
                if (fv) {
                    fseek(fv, 0, SEEK_END);
                    long fsize = ftell(fv);
                    fseek(fv, 0, SEEK_SET);

                    if (fsize > 12 && fsize <= INT32_MAX) {
                        std::vector<uint8_t> buf((size_t)fsize);
                        const size_t rd = fread(buf.data(), 1, buf.size(), fv);
                        uint32_t wav_sr = 0;
                        if (rd != buf.size() || !vibevoice_parse_wav_mono(buf.data(), buf.size(), ref_pcm, &wav_sr)) {
                            fprintf(stderr,
                                    "vibevoice TTS: cannot read voice WAV '%s' (need a RIFF/WAVE file with PCM "
                                    "8/16/24/32-bit or float samples)\n",
                                    voice_wav);
                        }
                        // Resample to 24 kHz if needed (σ-VAE encoders expect 24 kHz input).
                        if (!ref_pcm.empty() && wav_sr > 0 && wav_sr != 24000) {
                            std::vector<float> resampled;
                            vibevoice_resample_linear(ref_pcm, wav_sr, 24000, resampled);
                            if (verbosity >= 1)
                                fprintf(stderr,
                                        "vibevoice TTS: resampled voice ref %u Hz → 24000 Hz "
                                        "(%zu → %zu samples)\n",
                                        wav_sr, ref_pcm.size(), resampled.size());
                            ref_pcm = std::move(resampled);
                        }
                    }
                    fclose(fv);
                }

                int n_samples_ref = ref_pcm.size();
                if (n_samples_ref == 0) {
                    // An explicitly requested reference that cannot be used must not
                    // silently fall back to the generic voice (#589).
                    fprintf(stderr, "vibevoice TTS: voice reference '%s' unusable (%s); not synthesizing\n", voice_wav,
                            fv ? "unreadable or empty audio" : "cannot open file");
                    return nullptr;
                }
                if (n_samples_ref > 0) {
                    // Normalize to -25 dB FS (matches Microsoft's default).
                    vibevoice_normalize_ref_pcm(ref_pcm);

                    // The serving _process_speech_inputs path uses acoustic reference
                    // features only. The semantic sum in modeling_vibevoice.py is a
                    // training path; using it here regressed voice cloning (#589).
                    float sf = 0.196f, bf = -0.049f;
                    auto* tsf = G("speech_scaling_factor");
                    auto* tbf = G("speech_bias_factor");
                    if (tsf)
                        ggml_backend_tensor_get(tsf, &sf, 0, sizeof(float));
                    if (tbf)
                        ggml_backend_tensor_get(tbf, &bf, 0, sizeof(float));

                    int T_at = 0, vd_at = 0;
                    auto at_mean = run_encoder_stage(ctx, "at_enc", ref_pcm.data(), n_samples_ref, &T_at, &vd_at);
                    if (!at_mean.empty()) {
                        if (dump_dir)
                            vibevoice_dump_f32(dump_dir, "tts_voice_acoustic_mean", at_mean.data(), at_mean.size());
                        for (float& value : at_mean)
                            value = (value + bf) * sf;
                        if (dump_dir)
                            vibevoice_dump_f32(dump_dir, "tts_voice_acoustic_scaled", at_mean.data(), at_mean.size());
                        voice_embeds = run_connector_stage(ctx, "at_conn", at_mean.data(), T_at, vd_at);
                        if (!voice_embeds.empty()) {
                            n_voice_frames = T_at;
                            if (dump_dir)
                                vibevoice_dump_f32(dump_dir, "tts_voice_acoustic_connected", voice_embeds.data(),
                                                   voice_embeds.size());
                            if (verbosity >= 1)
                                fprintf(stderr, "vibevoice TTS: voice ref encoded: %d frames (acoustic)\n", T_at);
                        }
                    }
                }
            }
        }

        // #299: a realtime voice pack (vibevoice-voice-*.gguf) carries tts_lm KV
        // for vibevoice-realtime and is unusable by the 1.5B/7B base model, which
        // needs a reference WAV to encode. If such a pack was loaded but no WAV was
        // encoded, the base model has NO voice reference and would emit
        // unconditioned garbage/static. Fail with an actionable message instead of
        // silently producing noise.
        if (ctx->voice.tts_seq_len > 0 && n_voice_frames == 0) {
            fprintf(stderr, "vibevoice TTS: the 1.5B/7B base model cannot use realtime voice packs — "
                            "'vibevoice-voice-*.gguf' are built for vibevoice-realtime (they carry tts_lm "
                            "KV, not a reference the base model can encode). It needs a reference WAV:\n"
                            "    --voice /path/to/reference.wav\n"
                            "  or set CRISPASR_VIBEVOICE_VOICE_AUDIO=/path/to/reference.wav\n"
                            "  (or use the vibevoice-realtime model with these voice packs).\n");
            return nullptr;
        }

        // Dump voice clone intermediates for diff harness
        if (dump_dir && n_voice_frames > 0) {
            vibevoice_dump_f32(dump_dir, "tts_voice_embeds", voice_embeds.data(), voice_embeds.size());
        }

        // Build prompt tokens
        std::vector<int32_t> prompt;
        prompt.insert(prompt.end(), sys_ids.begin(), sys_ids.end());

        int voice_embed_start = -1;
        if (n_voice_frames > 0) {
            // Voice section: " Voice input:\n Speaker 0:" + <speech_start> + [placeholders] + <speech_end> + \n
            prompt.insert(prompt.end(), vp_ids.begin(), vp_ids.end());
            prompt.push_back(SPEECH_START);
            voice_embed_start = (int)prompt.size();
            for (int i = 0; i < n_voice_frames; i++)
                prompt.push_back(SPEECH_DIFFUSION); // placeholder tokens for voice frames
            prompt.push_back(SPEECH_END);
            prompt.insert(prompt.end(), nl_ids.begin(), nl_ids.end());
        }

        prompt.insert(prompt.end(), tp_ids.begin(), tp_ids.end());
        prompt.insert(prompt.end(), sp_ids.begin(), sp_ids.end());
        prompt.push_back(SPEECH_START);
        int prefix_len = (int)prompt.size();
        if (dump_dir)
            vibevoice_dump_i32(dump_dir, "tts_prompt_ids", prompt.data(), prompt.size());

        if (verbosity >= 1)
            fprintf(stderr, "vibevoice TTS (base): prompt %d tokens (%d voice frames)\n", prefix_len, n_voice_frames);

        // Embed prompt tokens
        auto prefix_embeds = run_token_embedding_lookup(ctx, prompt.data(), prefix_len);
        if ((int)prefix_embeds.size() != prefix_len * d_lm) {
            fprintf(stderr, "vibevoice TTS: embedding failed\n");
            return nullptr;
        }

        // Replace voice placeholder embeddings with actual speech features
        if (voice_embed_start >= 0 && n_voice_frames > 0) {
            for (int i = 0; i < n_voice_frames; i++)
                memcpy(prefix_embeds.data() + (size_t)(voice_embed_start + i) * d_lm,
                       voice_embeds.data() + (size_t)i * d_lm, d_lm * sizeof(float));
        }

        if (dump_dir)
            vibevoice_dump_f32(dump_dir, "tts_prompt_embeds", prefix_embeds.data(), prefix_embeds.size());

        // Allocate KV cache
        const int max_gen =
            core_vibevoice_tts::generation_budget(ctx->params.max_new_tokens, prefix_len, hp.context_length);
        if (max_gen <= 0) {
            fprintf(stderr, "vibevoice TTS (base): prompt exhausts decoder context (%d / %d)\n", prefix_len,
                    hp.context_length);
            return nullptr;
        }
        int max_ctx = prefix_len + max_gen;
        if (!ctx->kv_k || ctx->kv_max_ctx < max_ctx || ctx->kv_k->type != GGML_TYPE_F16) {
            if (ctx->kv_ctx)
                ggml_free(ctx->kv_ctx);
            if (ctx->kv_buf)
                ggml_backend_buffer_free(ctx->kv_buf);
            int hd = hp.head_dim, nkv = hp.n_kv_heads, nl = hp.n_lm_layers;
            size_t k_size = (size_t)ggml_type_size(GGML_TYPE_F16) * hd * max_ctx * nkv * nl;
            ggml_init_params kp = {2 * ggml_tensor_overhead(), nullptr, true};
            ctx->kv_ctx = ggml_init(kp);
            ctx->kv_k = ggml_new_tensor_4d(ctx->kv_ctx, GGML_TYPE_F16, hd, max_ctx, nkv, nl);
            ctx->kv_v = ggml_new_tensor_4d(ctx->kv_ctx, GGML_TYPE_F16, hd, max_ctx, nkv, nl);
            ctx->kv_buf = ggml_backend_alloc_buffer(ctx->backend, 2 * k_size);
            uint8_t* base = (uint8_t*)ggml_backend_buffer_get_base(ctx->kv_buf);
            ggml_backend_tensor_alloc(ctx->kv_buf, ctx->kv_k, base);
            ggml_backend_tensor_alloc(ctx->kv_buf, ctx->kv_v, base + k_size);
            ctx->kv_max_ctx = max_ctx;
        }
        ggml_backend_buffer_clear(ctx->kv_buf, 0);

        // Reuse the existing ASR decoder infrastructure
        // build_decoder_graph and run_decoder are defined inside vibevoice_transcribe
        // For the base model TTS, we need the same graph but output hidden states
        // at each step instead of (or in addition to) logits.

        // For simplicity, use the existing transcribe infrastructure:
        if (capture_dir && (prefix_len > 2048 || num_steps > 100)) {
            fprintf(stderr, "vibevoice first-frame capture: limit is 2048 prompt tokens / 100 diffusion steps\n");
            return nullptr;
        }
        // Bounded diagnostic: host-owned inputs, no graph output marking or default change.
        vibevoice_dump_i32(capture_dir, "tts_prompt_ids", prompt.data(), prompt.size());
        vibevoice_dump_f32(capture_dir, "tts_prompt_embeds", prefix_embeds.data(), prefix_embeds.size());
        // Prefill, then autoregressive generate. On speech_diffusion_id, run diffusion.

        // Prefill
        if (verbosity >= 1)
            fprintf(stderr, "vibevoice TTS (base): prefilling %d tokens...\n", prefix_len);

        std::vector<float> logits;
        // Use the existing build_decoder_graph lambda from vibevoice_transcribe
        // Actually we can't access it since it's inside another function.
        // Let me use run_lm_hidden_states for prefill (no KV cache though).
        // Better: duplicate the decoder graph builder inline.

        // Actually, the simplest approach: call vibevoice_transcribe with a special prompt
        // that triggers TTS generation. But that's hacky.

        // For now: use the prediction head + DPM solver from the Realtime path.
        // The base model's LM produces hidden states. We run the LM autoregressively,
        // and at each step check if the argmax token is SPEECH_DIFFUSION.
        // This requires the full decoder graph with logits output.

        auto run_dec = [&](const float* embeds, int n_tokens, int n_past, std::vector<float>& logits_out,
                           std::vector<float>& hidden_out) {
            return run_base_tts_decoder(ctx, embeds, n_tokens, n_past, ctx->kv_k, ctx->kv_v, logits_out, hidden_out);
        };

        // Prefill
        std::vector<float> logits_v, hidden_v;
        if (!run_dec(prefix_embeds.data(), prefix_len, 0, logits_v, hidden_v)) {
            fprintf(stderr, "vibevoice TTS (base): prefill failed\n");
            return nullptr;
        }
        if (dump_dir) {
            vibevoice_dump_f32(dump_dir, "tts_prefill_hidden", hidden_v.data(), hidden_v.size());
            vibevoice_dump_f32(dump_dir, "tts_prefill_logits", logits_v.data(), logits_v.size());
        }
        int32_t capture_prefill_dimensions[] = {prefix_len, (int32_t)logits_v.size()};
        vibevoice_dump_i32(capture_dir, "tts_prefill_dimensions", capture_prefill_dimensions, 2);
        vibevoice_dump_f32(capture_dir, "tts_prefill_hidden", hidden_v.data(), hidden_v.size());
        vibevoice_dump_f32(capture_dir, "tts_prefill_logits", logits_v.data(), logits_v.size());
        if (prefill_only) {
            int32_t complete[] = {hp.n_lm_layers, prefix_len, hp.d_lm, (int32_t)logits_v.size()};
            vibevoice_dump_i32(capture_dir, "prefill_capture_complete", complete, 4);
            fprintf(stderr, "vibevoice prefill-only capture complete (diagnostic exit; no diffusion/audio)\n");
            return nullptr;
        }
        int n_past = prefix_len;
        const auto t_pure_infer_start = std::chrono::high_resolution_clock::now();

        // Upstream base generate(refresh_negative=True) forwards the previous LM
        // input through a separate history whenever a diffusion token is selected.
        // Realtime's fixed negative conditioning recipe does not apply here.
        const char* refresh_env = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_REFRESH_NEGATIVE");
        const bool refresh_negative = refresh_env && strcmp(refresh_env, "0") != 0;
        const int32_t start_id = SPEECH_START;
        auto negative_input = run_token_embedding_lookup(ctx, &start_id, 1);
        if (negative_input.size() != (size_t)hp.d_lm)
            return nullptr;
        std::vector<float> neg_cond(hp.d_lm, 0.0f);
        int neg_n_past = 0;
        if (refresh_negative) {
            if (ctx->kv_neg_buf)
                ggml_backend_buffer_free(ctx->kv_neg_buf);
            if (ctx->kv_neg_ctx)
                ggml_free(ctx->kv_neg_ctx);
            ggml_init_params kp = {2 * ggml_tensor_overhead(), nullptr, true};
            ctx->kv_neg_ctx = ggml_init(kp);
            ctx->kv_neg_k =
                ggml_new_tensor_4d(ctx->kv_neg_ctx, GGML_TYPE_F16, hp.head_dim, max_gen, hp.n_kv_heads, hp.n_lm_layers);
            ctx->kv_neg_v = ggml_dup_tensor(ctx->kv_neg_ctx, ctx->kv_neg_k);
            ctx->kv_neg_buf = ggml_backend_alloc_ctx_tensors(ctx->kv_neg_ctx, ctx->backend);
            if (!ctx->kv_neg_buf)
                return nullptr;
            ggml_backend_buffer_clear(ctx->kv_neg_buf, 0);
        } else {
            neg_cond = run_qwen2_prefill_no_kv(ctx, negative_input.data(), 1, "lm", hp.n_lm_layers, true, false);
            if (neg_cond.size() != (size_t)hp.d_lm)
                return nullptr;
        }

        // Autoregressive generation
        ddim_schedule sched = make_ddim_schedule(num_steps);
        float scaling_factor = 0.196f, bias_factor = -0.049f;
        {
            auto* sf = G("speech_scaling_factor");
            auto* bf = G("speech_bias_factor");
            if (sf)
                ggml_backend_tensor_get(sf, &scaling_factor, 0, sizeof(float));
            if (bf)
                ggml_backend_tensor_get(bf, &bias_factor, 0, sizeof(float));
        }

        std::vector<float> all_latents;
        mt19937_state rng;
        {
            uint32_t seed = 42;
            if (const char* sv = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_SEED")) {
                seed = (uint32_t)strtoul(sv, nullptr, 0);
            }
            if (ctx->params.seed != 0)
                seed = ctx->params.seed;
            mt19937_seed(rng, seed);
        }
        // Opt in until reference intermediates and decoded speech are qualified.
        const char* semantic_setting = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_SEMANTIC_FEEDBACK");
        const bool semantic_feedback = semantic_setting && semantic_setting[0] == '1';
        vibevoice_codec_stream feedback_decoder, feedback_semantic;
        int speech_frames = 0;
        const char* stop_reason = "generation budget";

        if (verbosity >= 1)
            fprintf(stderr, "vibevoice TTS (base): generating speech autoregressively (budget %d tokens)...\n",
                    max_gen);

        // Match upstream's speech-only logits processor. Keep opt-in until
        // decoded output qualifies the change on the affected Metal Q4 path.
        const char* constraint_env = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_TOKEN_CONSTRAINT");
        const bool constrain_tokens = constraint_env && constraint_env[0] == '1';
        std::vector<int32_t> capture_tokens;
        for (int step = 0; step < max_gen; step++) {
            if (capture_dir && step >= 64)
                return nullptr;
            const int best = core_vibevoice_tts::select_base_token(logits_v.data(), logits_v.size(), constrain_tokens);
            if (capture_dir)
                capture_tokens.push_back(best);
            if (best < 0) {
                stop_reason = "no valid control token";
                break;
            }

            if (verbosity >= 2 || (verbosity >= 1 && step < 10)) {
                const char* piece = (best >= 0 && best < (int)m.vocab.size()) ? m.vocab[best].c_str() : "?";
                fprintf(stderr, "  step %d: token=%d (%s)\n", step, best, piece);
            }

            if (best == SPEECH_END || best == EOS_TOKEN) {
                stop_reason = best == SPEECH_END ? "speech end" : "EOS";
                if (verbosity >= 1)
                    fprintf(stderr, "  stop at step %d (token %d), %d speech frames\n", step, best, speech_frames);
                break;
            }

            // In the single-sample runtime, discarding the visible negative
            // history except its first speech-start KV is equivalent to upstream's
            // mask reset plus copying the first KV to the last visible position.
            // Compacting the masked prefix also preserves cumsum-based RoPE positions.
            if (refresh_negative && best == SPEECH_START && neg_n_past > 0)
                neg_n_past = 1;

            if (best == SPEECH_DIFFUSION) {
                if (refresh_negative) {
                    std::vector<float> unused_logits;
                    if (!run_base_tts_decoder(ctx, negative_input.data(), 1, neg_n_past, ctx->kv_neg_k, ctx->kv_neg_v,
                                              unused_logits, neg_cond)) {
                        stop_reason = "negative decoder failed";
                        break;
                    }
                    neg_n_past++;
                    if (dump_dir) {
                        const std::string stage = "tts_negative_hidden_" + std::to_string(speech_frames);
                        vibevoice_dump_f32(dump_dir, stage.c_str(), neg_cond.data(), neg_cond.size());
                    }
                }
                // Run diffusion: hidden_v is the LM hidden state at this position
                std::vector<float> z(vae_dim);
                std::vector<float> prev_x0(vae_dim, 0.0f);
                fill_base_cfg_gaussian_noise(z.data(), vae_dim, rng);
                const char* first_dir = speech_frames == 0 ? capture_dir : nullptr;
                vibevoice_dump_f32(first_dir, "tts_noise_frame0", z.data(), z.size());
                vibevoice_dump_f32(first_dir, "tts_pos_condition_frame0", hidden_v.data(), hidden_v.size());
                vibevoice_dump_f32(first_dir, "tts_neg_condition_frame0", neg_cond.data(), neg_cond.size());
                vibevoice_dump_f32(first_dir, "tts_negative_input_frame0", negative_input.data(),
                                   negative_input.size());
                int32_t position_info[] = {step, n_past, neg_n_past};
                vibevoice_dump_i32(first_dir, "tts_frame0_positions", position_info, 3);
                vibevoice_dump_i32(first_dir, "tts_frame0_selected_tokens", capture_tokens.data(),
                                   capture_tokens.size());
                vibevoice_dump_i32(first_dir, "tts_frame0_timesteps", sched.timesteps.data(), sched.timesteps.size());
                auto capture_stage = [&](const char* label, int si, const std::vector<float>& values) {
                    if (!first_dir || si >= 100)
                        return;
                    char name[96];
                    snprintf(name, sizeof(name), "tts_frame0_%s_s%03d", label, si);
                    vibevoice_dump_f32(first_dir, name, values.data(), values.size());
                };

                int completed_steps = 0;
                for (int si = 0; si < num_steps; si++) {
                    float t = (float)sched.timesteps[si];
                    std::vector<float> t_sin(256);
                    compute_sinusoidal_embed(t, t_sin.data(), 256);

                    ggml_cgraph* gf = get_pred_head_graph(ctx, 2);
                    ggml_backend_sched_t psched = get_pred_head_sched(ctx);
                    ggml_backend_sched_reset(psched);
                    if (!ggml_backend_sched_alloc_graph(psched, gf))
                        break;
                    std::vector<float> z_pair(vae_dim * 2);
                    memcpy(z_pair.data(), z.data(), vae_dim * sizeof(float));
                    memcpy(z_pair.data() + vae_dim, z.data(), vae_dim * sizeof(float));
                    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "pred_noisy"), z_pair.data(), 0,
                                            vae_dim * 2 * sizeof(float));
                    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "pred_t_sin"), t_sin.data(), 0,
                                            256 * sizeof(float));
                    // Pass BOTH our positive hidden state and our calculated neg_cond
                    std::vector<float> cond_pair((size_t)d_lm * 2);
                    memcpy(cond_pair.data(), hidden_v.data(), d_lm * sizeof(float));
                    memcpy(cond_pair.data() + d_lm, neg_cond.data(), d_lm * sizeof(float));
                    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "pred_condition"), cond_pair.data(), 0,
                                            (size_t)d_lm * 2 * sizeof(float));

                    if (ggml_backend_sched_graph_compute(psched, gf) != GGML_STATUS_SUCCESS)
                        break;
                    std::vector<float> v_both(vae_dim * 2);
                    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "pred_output"), v_both.data(), 0,
                                            vae_dim * 2 * sizeof(float));

                    // CFG interpolation: v = uncond + cfg_scale * (cond - uncond)
                    std::vector<float> v_cfg(vae_dim);
                    for (int i = 0; i < vae_dim; i++) {
                        float v_cond = v_both[i];             // positive
                        float v_uncond = v_both[vae_dim + i]; // negative
                        v_cfg[i] = v_uncond + cfg_scale * (v_cond - v_uncond);
                    }

                    capture_stage("v_both", si, v_both);
                    capture_stage("v_cfg", si, v_cfg);
                    int t_cur = sched.timesteps[si];
                    std::vector<float> x0(vae_dim);
                    v_to_x0(z.data(), v_cfg.data(), x0.data(), vae_dim, sched.alphas_cumprod[t_cur]);
                    bool is_last = (si == num_steps - 1);
                    if (si == 0 || is_last) {
                        dpm_first_order(sched, si, z.data(), x0.data(), vae_dim);
                    } else {
                        dpm_second_order(sched, si, z.data(), x0.data(), prev_x0.data(), si - 1, vae_dim);
                    }
                    capture_stage("x0", si, x0);
                    capture_stage("z", si, z);
                    ++completed_steps;
                    prev_x0 = x0;
                }

                vibevoice_dump_f32(first_dir, "tts_latent_frame0", z.data(), z.size());
                if (first_dir) {
                    if (completed_steps != num_steps)
                        return nullptr;
                    int32_t complete[] = {vae_dim, d_lm, num_steps};
                    vibevoice_dump_i32(first_dir, "capture_complete", complete, 3);
                    fprintf(stderr, "vibevoice first-frame capture complete (diagnostic exit; no audio)\n");
                    return nullptr;
                }
                all_latents.insert(all_latents.end(), z.begin(), z.end());
                speech_frames++;

                // Feed speech latent back via acoustic connector
                auto speech_embed = run_connector_stage(ctx, "at_conn", z.data(), 1, vae_dim);
                if (speech_embed.empty()) {
                    stop_reason = "acoustic connector failed";
                    break;
                }

                if (semantic_feedback) {
                    std::vector<float> scaled_frame(vae_dim);
                    for (int i = 0; i < vae_dim; ++i)
                        scaled_frame[i] = z[i] / scaling_factor - bias_factor;
                    std::vector<float> pcm;
                    auto features = vibevoice_generated_semantic(ctx, scaled_frame.data(), feedback_decoder,
                                                                 feedback_semantic, pcm);
                    if (features.empty()) {
                        stop_reason = "generated semantic encoder failed";
                        break;
                    }
                    auto semantic_embed = run_connector_stage(ctx, "se_conn", features.data(), 1, hp.vae_dim_semantic);
                    if (semantic_embed.size() != speech_embed.size()) {
                        stop_reason = "semantic connector failed";
                        break;
                    }
                    if (dump_dir) {
                        char name[80];
                        snprintf(name, sizeof(name), "tts_feedback_pcm_f%04d", speech_frames - 1);
                        vibevoice_dump_f32(dump_dir, name, pcm.data(), pcm.size());
                        snprintf(name, sizeof(name), "tts_feedback_semantic_f%04d", speech_frames - 1);
                        vibevoice_dump_f32(dump_dir, name, features.data(), features.size());
                        snprintf(name, sizeof(name), "tts_feedback_acoustic_embed_f%04d", speech_frames - 1);
                        vibevoice_dump_f32(dump_dir, name, speech_embed.data(), speech_embed.size());
                        snprintf(name, sizeof(name), "tts_feedback_semantic_embed_f%04d", speech_frames - 1);
                        vibevoice_dump_f32(dump_dir, name, semantic_embed.data(), semantic_embed.size());
                    }
                    for (size_t i = 0; i < speech_embed.size(); ++i)
                        speech_embed[i] += semantic_embed[i];
                    if (dump_dir) {
                        char name[80];
                        snprintf(name, sizeof(name), "tts_feedback_combined_embed_f%04d", speech_frames - 1);
                        vibevoice_dump_f32(dump_dir, name, speech_embed.data(), speech_embed.size());
                    }
                }

                if (refresh_negative)
                    negative_input = speech_embed;

                // LM step with speech embedding
                if (!run_dec(speech_embed.data(), 1, n_past, logits_v, hidden_v)) {
                    stop_reason = "decoder failed";
                    break;
                }
                n_past++;
            } else {
                // Regular text token — embed and feed to LM
                const int32_t tid = best;
                auto tok_emb = run_token_embedding_lookup(ctx, &tid, 1);
                if (tok_emb.size() != (size_t)hp.d_lm) {
                    stop_reason = "token embedding failed";
                    break;
                }
                if (refresh_negative)
                    negative_input = tok_emb;
                if (!run_dec(tok_emb.data(), 1, n_past, logits_v, hidden_v)) {
                    stop_reason = "decoder failed";
                    break;
                }
                n_past++;
            }
        }

        if (verbosity >= 1)
            fprintf(stderr, "vibevoice TTS (base): stopped: %s; %d speech frames\n", stop_reason, speech_frames);

        if (all_latents.empty()) {
            fprintf(stderr, "vibevoice TTS (base): no speech frames generated\n");
            return nullptr;
        }

        // Scale and decode
        int total_latent = (int)all_latents.size();
        int actual_frames = total_latent / vae_dim;
        std::vector<float> scaled(total_latent);
        for (int i = 0; i < total_latent; i++)
            scaled[i] = all_latents[i] / scaling_factor - bias_factor;

        ggml_cgraph* dec_gf = build_vae_decoder_graph(ctx, actual_frames);
        ggml_backend_sched_reset(ctx->sched);
        // VAE decoder is a 7-stage σ-VAE conv stack with 3200x upsample.
        // Per-backend issues running it as a single graph:
        //   - Metal: Apple's GPU interactivity watchdog kills the command
        //     buffer when it exceeds ~5s.
        //   - Vulkan on Intel iGPUs: the largest dispatches exceed
        //     `maxComputeWorkGroupCount` (issue #52).
        // Override via VIBEVOICE_VAE_BACKEND={auto|cpu|gpu}.
        if (vibevoice_vae_should_use_cpu(ctx->backend, ctx->backend_cpu)) {
            for (int i = 0; i < ggml_graph_n_nodes(dec_gf); i++) {
                ggml_backend_sched_set_tensor_backend(ctx->sched, ggml_graph_node(dec_gf, i), ctx->backend_cpu);
            }
        }
        if (!ggml_backend_sched_alloc_graph(ctx->sched, dec_gf))
            return nullptr;
        ggml_backend_tensor_set(ggml_graph_get_tensor(dec_gf, "dec_latent"), scaled.data(), 0,
                                total_latent * sizeof(float));
        if (ggml_backend_sched_graph_compute(ctx->sched, dec_gf) != GGML_STATUS_SUCCESS)
            return nullptr;

        ggml_tensor* audio_out = ggml_graph_get_tensor(dec_gf, "dec_audio");
        int total_audio = (int)audio_out->ne[0] * (int)audio_out->ne[1];
        std::vector<float> raw_audio((size_t)total_audio);
        ggml_backend_tensor_get(audio_out, raw_audio.data(), 0, (size_t)total_audio * sizeof(float));

        // Trim leading silence
        int trim_start = 0;
        for (int i = 0; i < total_audio; i++) {
            if (fabsf(raw_audio[i]) > 0.005f) {
                trim_start = std::max(0, i - 800);
                break;
            }
        }
        // Trim trailing silence (mirrors leading trim; prevents loose EOS generating extra frames)
        int trim_end = total_audio;
        for (int i = total_audio - 1; i >= trim_start; i--) {
            if (fabsf(raw_audio[i]) > 0.005f) {
                trim_end = std::min(total_audio, i + 800);
                break;
            }
        }
        int trimmed_len = trim_end - trim_start;

        if (verbosity >= 1)
            fprintf(stderr, "vibevoice TTS (base): %d frames → %d samples (%.2f sec)\n", actual_frames, trimmed_len,
                    trimmed_len / 24000.0f);

        float* out_buf = (float*)malloc((size_t)trimmed_len * sizeof(float));
        if (!out_buf)
            return nullptr;
        memcpy(out_buf, raw_audio.data() + trim_start, (size_t)trimmed_len * sizeof(float));
        if (out_n_samples)
            *out_n_samples = trimmed_len;
        if (crispasr_env::get("CRISPASR_VIBEVOICE_BENCH")) {
            const auto t_pure_infer_end = std::chrono::high_resolution_clock::now();
            double infer_sec = std::chrono::duration<double>(t_pure_infer_end - t_pure_infer_start).count();
            double audio_sec = trimmed_len / 24000.0;
            if (audio_sec > 0.0) {
                fprintf(stderr, "\n[BENCH] Pure Inference RTF: %.3f (Audio: %.2fs | Compute: %.2fs)\n\n",
                        infer_sec / audio_sec, audio_sec, infer_sec);
            }
        }

        return out_buf;
    }

    // ── Realtime-0.5B Streaming Model TTS Path (below) ──
    vibevoice_dump_i32(dump_dir, "tts_token_ids", text_ids.data(), text_ids.size());

    // Build TTS prompt: system + user with text + assistant start
    // Same Qwen2 chat template as ASR but with TTS system prompt.
    const int IM_START = 151644;
    const int IM_END = 151645;
    std::vector<int32_t> prompt;
    // <|im_start|>system\nYou are a helpful assistant that generates speech.<|im_end|>\n
    std::vector<int32_t> sys_toks = {IM_START, 8948, 198}; // system\n
    auto sys_text = tokenize_text_greedy(m, "You are a helpful assistant that generates speech from text.");
    prompt.insert(prompt.end(), sys_toks.begin(), sys_toks.end());
    prompt.insert(prompt.end(), sys_text.begin(), sys_text.end());
    prompt.push_back(IM_END);
    prompt.push_back(198); // \n
    // <|im_start|>user\nPlease read the following text aloud: {text}<|im_end|>\n
    // Tokenize the full user message in one pass for correct BPE merges
    prompt.push_back(IM_START);
    prompt.push_back(872); // user
    prompt.push_back(198); // \n
    std::string user_msg = std::string("Please read the following text aloud: ") + text;
    auto user_tokens = tokenize_text_greedy(m, user_msg.c_str());
    prompt.insert(prompt.end(), user_tokens.begin(), user_tokens.end());
    prompt.push_back(IM_END);
    prompt.push_back(198); // \n
    // <|im_start|>assistant\n
    prompt.push_back(IM_START);
    prompt.push_back(77091); // assistant
    prompt.push_back(198);   // \n

    int prefix_len = (int)prompt.size();

    // With voice prompt loaded: skip the template, use only text tokens as input
    // The voice KV cache already contains the system/chat context
    bool has_voice = ctx->voice.tts_seq_len > 0;
    if (has_voice) {
        // Process text in windows of TTS_TEXT_WINDOW_SIZE=5 (matching official pipeline)
        int tts_text_window = 5;
        int first_window = std::min((int)text_ids.size(), tts_text_window);
        prompt.assign(text_ids.begin(), text_ids.begin() + first_window);
        prefix_len = (int)prompt.size();
    }

    // Detect TTS LM presence
    bool has_tts_lm = hp.tts_n_layers > 0 && G("tts_lm.tok_emb.weight");
    const char* lm_prefix = has_tts_lm ? "tts_lm" : "lm";
    int lm_n_layers = has_tts_lm ? hp.tts_n_layers : hp.n_lm_layers;

    if (verbosity >= 1) {
        fprintf(stderr, "vibevoice TTS: prompt %d tokens, using %s (%d layers)\n", prefix_len,
                has_tts_lm ? "TTS LM" : "base LM", lm_n_layers);
    }

    // 2. Embed prompt tokens (use TTS LM's embedding if available)
    std::string emb_key = has_tts_lm ? "tts_lm.tok_emb.weight" : "lm.tok_emb.weight";
    // Use ggml_get_rows with the right embedding table
    auto prefix_embeds = [&]() -> std::vector<float> {
        auto it = m.tensors.find(emb_key);
        if (it == m.tensors.end() || !it->second)
            return run_token_embedding_lookup(ctx, prompt.data(), prefix_len);

        size_t mem = ctx->compute_meta.size();
        ggml_init_params ip = {mem, ctx->compute_meta.data(), true};
        ggml_context* ctx0 = ggml_init(ip);
        const ggml_context_ptr ctx0_owner(ctx0);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 4096, false);

        ggml_tensor* inp = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, prefix_len);
        ggml_set_name(inp, "tts_tok_ids");
        ggml_set_input(inp);
        ggml_tensor* out = ggml_get_rows(ctx0, it->second, inp);
        ggml_set_name(out, "tts_tok_emb");
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ggml_backend_sched_reset(ctx->sched);
        if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
            return {};
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "tts_tok_ids"), prompt.data(), 0,
                                (size_t)prefix_len * sizeof(int32_t));
        if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS)
            return {};
        std::vector<float> embs((size_t)prefix_len * d_lm);
        ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "tts_tok_emb"), embs.data(), 0, embs.size() * sizeof(float));
        return embs;
    }();
    if ((int)prefix_embeds.size() != prefix_len * d_lm) {
        fprintf(stderr, "vibevoice TTS: token embedding failed\n");
        return nullptr;
    }

    // Extract type embeddings (text=1, speech=0) into reusable vectors
    std::vector<float> text_type_emb(d_lm, 0.0f);

    std::vector<float> all_base_hidden; // base LM hidden states for ALL text tokens (voice mode)

    // 2b. If TTS LM: add type embeddings FIRST, then splice base LM hidden
    //     (matching reference: embed → type_embed → splice overwrites type at text positions)
    if (has_tts_lm) {
        // Add type embedding: tts_input_types[1] for text, tts_input_types[0] for speech
        // Use ggml_get_rows to handle F16/Q4_K weight types correctly
        ggml_tensor* type_w = G("tts_types.weight");
        if (type_w) {
            // type_w is [d_lm, 2] in ggml (ne[0]=d_lm, ne[1]=2).
            // Row 1 = text type embedding.
            size_t mem = ctx->compute_meta.size();
            ggml_init_params ip2 = {mem, ctx->compute_meta.data(), true};
            ggml_context* ctx2 = ggml_init(ip2);
            const ggml_context_ptr ctx2_owner(ctx2);
            ggml_cgraph* gf2 = ggml_new_graph_custom(ctx2, 256, false);

            int32_t type_id = 1; // text
            ggml_tensor* idx = ggml_new_tensor_1d(ctx2, GGML_TYPE_I32, 1);
            ggml_set_name(idx, "type_idx");
            ggml_set_input(idx);
            ggml_tensor* row = ggml_get_rows(ctx2, type_w, idx);
            ggml_set_name(row, "type_emb");
            ggml_set_output(row);
            ggml_build_forward_expand(gf2, row);

            ggml_backend_sched_reset(ctx->sched);
            if (ggml_backend_sched_alloc_graph(ctx->sched, gf2)) {
                ggml_backend_tensor_set(ggml_graph_get_tensor(gf2, "type_idx"), &type_id, 0, sizeof(int32_t));
                if (ggml_backend_sched_graph_compute(ctx->sched, gf2) == GGML_STATUS_SUCCESS) {
                    ggml_backend_tensor_get(ggml_graph_get_tensor(gf2, "type_emb"), text_type_emb.data(), 0,
                                            d_lm * sizeof(float));
                    for (int i = 0; i < prefix_len; i++)
                        for (int j = 0; j < d_lm; j++)
                            prefix_embeds[(size_t)i * d_lm + j] += text_type_emb[j];
                    if (verbosity >= 2)
                        fprintf(stderr, "  added tts_input_types[text] to %d positions\n", prefix_len);
                }
            }
        }

        // With voice prompt: skip base LM splicing (voice KV already provides context)
        // Without voice: compute base LM hidden for windowed text processing.
        // The reference pipeline always uses interleaved text/speech windows (never a
        // chat-template bulk prefill with a tail-splice). Storing all_base_hidden here
        // lets process_text_window add type_emb correctly, matching forward_tts_lm.
        if (!has_voice) {
            all_base_hidden = run_lm_hidden_states(ctx, text_ids.data(), (int)text_ids.size(), true);
            vibevoice_dump_f32(dump_dir, "tts_base_lm_hidden", all_base_hidden.data(), all_base_hidden.size());
            if (verbosity >= 1 && !all_base_hidden.empty())
                fprintf(stderr, "  base LM (no voice KV): %d text embeddings ready for windowed TTS\n",
                        (int)text_ids.size());
        } else {
            // With voice: run base LM on text tokens WITH voice.lm KV cache.
            // The official pipeline: forward_lm(text_tokens) with voice.lm KV (74 tokens context)
            // We build a temporary KV cache for the 4-layer base LM, pre-fill from voice.lm,
            // then run the base LM transformer with positions starting at voice.lm.seq_len.

            int base_n_layers = hp.n_lm_layers;   // 4 for Realtime model
            int base_vsl = ctx->voice.lm_seq_len; // 74
            int n_text = (int)text_ids.size();

            // Allocate temporary base LM KV cache
            int base_max_ctx = base_vsl + n_text + 16;
            size_t base_k_size =
                (size_t)ggml_type_size(GGML_TYPE_F16) * hp.head_dim * base_max_ctx * hp.n_kv_heads * base_n_layers;
            ggml_init_params bkp = {2 * ggml_tensor_overhead(), nullptr, true};
            ggml_context* base_kv_ctx = ggml_init(bkp);
            ggml_tensor* base_kv_k =
                ggml_new_tensor_4d(base_kv_ctx, GGML_TYPE_F16, hp.head_dim, base_max_ctx, hp.n_kv_heads, base_n_layers);
            ggml_tensor* base_kv_v =
                ggml_new_tensor_4d(base_kv_ctx, GGML_TYPE_F16, hp.head_dim, base_max_ctx, hp.n_kv_heads, base_n_layers);
            ggml_backend_buffer_t base_kv_buf = ggml_backend_alloc_buffer(ctx->backend, 2 * base_k_size);
            uint8_t* base_ptr = (uint8_t*)ggml_backend_buffer_get_base(base_kv_buf);
            ggml_backend_tensor_alloc(base_kv_buf, base_kv_k, base_ptr);
            ggml_backend_tensor_alloc(base_kv_buf, base_kv_v, base_ptr + base_k_size);
            ggml_backend_buffer_clear(base_kv_buf, 0);

            // Pre-fill base LM KV from voice.lm
            size_t el_size = ggml_type_size(GGML_TYPE_F16);
            for (int il = 0; il < base_n_layers; il++) {
                for (int kv_type = 0; kv_type < 2; kv_type++) {
                    char vname[128];
                    snprintf(vname, sizeof(vname), "voice.lm.%d.%s", il, kv_type == 0 ? "k" : "v");
                    auto it = ctx->voice.tensors.find(vname);
                    if (it == ctx->voice.tensors.end())
                        continue;
                    ggml_tensor* src = it->second;
                    ggml_tensor* dst = (kv_type == 0) ? base_kv_k : base_kv_v;
                    size_t head_src_bytes = (size_t)hp.head_dim * base_vsl * el_size;
                    size_t head_dst_stride = (size_t)hp.head_dim * base_max_ctx * el_size;
                    size_t src_bytes = ggml_nbytes(src);
                    std::vector<uint8_t> tmp(src_bytes);
                    ggml_backend_tensor_get(src, tmp.data(), 0, src_bytes);
                    size_t layer_off = (size_t)il * dst->nb[3];
                    for (int ih = 0; ih < hp.n_kv_heads; ih++) {
                        ggml_backend_tensor_set(dst, tmp.data() + (size_t)ih * head_src_bytes,
                                                layer_off + (size_t)ih * head_dst_stride, head_src_bytes);
                    }
                }
            }

            // Run base LM (4 layers) on text tokens with KV cache. The official realtime
            // loop feeds text to forward_lm in 5-token windows; doing the same here keeps
            // the base-LM KV writes and hidden states aligned with the TTS interleave.
            auto base_embeds = run_token_embedding_lookup(ctx, text_ids.data(), n_text);
            if ((int)base_embeds.size() == n_text * d_lm) {
                const int base_text_window = 5;
                int base_n_past = base_vsl;
                all_base_hidden.assign((size_t)n_text * d_lm, 0.0f);

                for (int cursor = 0; cursor < n_text; cursor += base_text_window) {
                    int win_len = std::min(base_text_window, n_text - cursor);
                    int Lk = base_n_past + win_len;
                    size_t mem = ctx->compute_meta.size();
                    ggml_init_params ip_b = {mem, ctx->compute_meta.data(), true};
                    ggml_context* ctx_b = ggml_init(ip_b);
                    ggml_cgraph* gf_b = ggml_new_graph_custom(ctx_b, 65536, false);

                    ggml_tensor* emb_t = ggml_new_tensor_2d(ctx_b, GGML_TYPE_F32, d_lm, win_len);
                    ggml_set_name(emb_t, "base_in");
                    ggml_set_input(emb_t);
                    ggml_tensor* positions = ggml_new_tensor_1d(ctx_b, GGML_TYPE_I32, win_len);
                    ggml_set_name(positions, "base_pos");
                    ggml_set_input(positions);
                    ggml_tensor* causal_mask = ggml_new_tensor_2d(ctx_b, GGML_TYPE_F16, Lk, win_len);
                    ggml_set_name(causal_mask, "base_mask");
                    ggml_set_input(causal_mask);

                    ggml_tensor* cur = emb_t;
                    for (int il = 0; il < base_n_layers; il++) {
                        char p[64];
                        snprintf(p, sizeof(p), "lm.layers.%d", il);
                        ggml_tensor* residual = cur;
                        cur = ggml_rms_norm(ctx_b, cur, 1e-6f);
                        cur = ggml_mul(ctx_b, cur, G(std::string(p) + ".attn_ln.weight"));
                        {
                            ggml_tensor* Q = ggml_mul_mat(ctx_b, G(std::string(p) + ".attn.q_proj.weight"), cur);
                            auto* qb = G(std::string(p) + ".attn.q_proj.bias");
                            if (qb)
                                Q = ggml_add(ctx_b, Q, qb);
                            ggml_tensor* K = ggml_mul_mat(ctx_b, G(std::string(p) + ".attn.k_proj.weight"), cur);
                            auto* kb = G(std::string(p) + ".attn.k_proj.bias");
                            if (kb)
                                K = ggml_add(ctx_b, K, kb);
                            ggml_tensor* V = ggml_mul_mat(ctx_b, G(std::string(p) + ".attn.v_proj.weight"), cur);
                            auto* vb = G(std::string(p) + ".attn.v_proj.bias");
                            if (vb)
                                V = ggml_add(ctx_b, V, vb);
                            Q = ggml_reshape_3d(ctx_b, Q, hp.head_dim, hp.n_heads, win_len);
                            K = ggml_reshape_3d(ctx_b, K, hp.head_dim, hp.n_kv_heads, win_len);
                            V = ggml_reshape_3d(ctx_b, V, hp.head_dim, hp.n_kv_heads, win_len);
                            Q = ggml_rope_ext(ctx_b, Q, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0,
                                              hp.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                            K = ggml_rope_ext(ctx_b, K, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0,
                                              hp.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                            ggml_tensor* K_perm = ggml_permute(ctx_b, K, 0, 2, 1, 3);
                            ggml_tensor* V_perm = ggml_permute(ctx_b, V, 0, 2, 1, 3);
                            ggml_tensor* k_view =
                                ggml_view_4d(ctx_b, base_kv_k, hp.head_dim, win_len, hp.n_kv_heads, 1, base_kv_k->nb[1],
                                             base_kv_k->nb[2], base_kv_k->nb[3],
                                             (size_t)il * base_kv_k->nb[3] + (size_t)base_n_past * base_kv_k->nb[1]);
                            ggml_tensor* v_view =
                                ggml_view_4d(ctx_b, base_kv_v, hp.head_dim, win_len, hp.n_kv_heads, 1, base_kv_v->nb[1],
                                             base_kv_v->nb[2], base_kv_v->nb[3],
                                             (size_t)il * base_kv_v->nb[3] + (size_t)base_n_past * base_kv_v->nb[1]);
                            ggml_build_forward_expand(gf_b, ggml_cpy(ctx_b, K_perm, k_view));
                            ggml_build_forward_expand(gf_b, ggml_cpy(ctx_b, V_perm, v_view));
                            ggml_tensor* Kf = ggml_cont(
                                ctx_b, ggml_view_3d(ctx_b, base_kv_k, hp.head_dim, Lk, hp.n_kv_heads, base_kv_k->nb[1],
                                                    base_kv_k->nb[2], (size_t)il * base_kv_k->nb[3]));
                            ggml_tensor* Vf = ggml_cont(
                                ctx_b, ggml_view_3d(ctx_b, base_kv_v, hp.head_dim, Lk, hp.n_kv_heads, base_kv_v->nb[1],
                                                    base_kv_v->nb[2], (size_t)il * base_kv_v->nb[3]));
                            Q = ggml_cont(ctx_b, ggml_permute(ctx_b, Q, 0, 2, 1, 3));
                            float scale = 1.0f / sqrtf((float)hp.head_dim);
                            ggml_tensor* attn =
                                vibevoice_sdpa(ctx_b, Q, Kf, Vf, causal_mask, scale, vibevoice_tts_use_flash_attn());
                            attn = ggml_reshape_2d(ctx_b, attn, d_lm, win_len);
                            attn = ggml_mul_mat(ctx_b, G(std::string(p) + ".attn.o_proj.weight"), attn);
                            cur = ggml_add(ctx_b, residual, attn);
                        }
                        residual = cur;
                        cur = ggml_rms_norm(ctx_b, cur, 1e-6f);
                        cur = ggml_mul(ctx_b, cur, G(std::string(p) + ".ffn_ln.weight"));
                        ggml_tensor* ffn = core_ffn::swiglu(ctx_b, cur, G(std::string(p) + ".ffn.gate.weight"),
                                                            G(std::string(p) + ".ffn.up.weight"),
                                                            G(std::string(p) + ".ffn.down.weight"));
                        cur = ggml_add(ctx_b, residual, ffn);
                    }
                    ggml_set_name(cur, "base_out");
                    ggml_set_output(cur);
                    ggml_build_forward_expand(gf_b, cur);

                    ggml_backend_sched_reset(ctx->sched);
                    bool ok = false;
                    if (ggml_backend_sched_alloc_graph(ctx->sched, gf_b)) {
                        ggml_backend_tensor_set(ggml_graph_get_tensor(gf_b, "base_in"),
                                                base_embeds.data() + (size_t)cursor * d_lm, 0,
                                                (size_t)win_len * d_lm * sizeof(float));
                        std::vector<int32_t> bpos(win_len);
                        for (int i = 0; i < win_len; i++)
                            bpos[i] = base_n_past + i;
                        ggml_backend_tensor_set(ggml_graph_get_tensor(gf_b, "base_pos"), bpos.data(), 0,
                                                bpos.size() * sizeof(int32_t));
                        std::vector<ggml_fp16_t> bmask((size_t)win_len * Lk, ggml_fp32_to_fp16(0.0f));
                        ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
                        for (int q = 0; q < win_len; q++)
                            for (int k = base_n_past + q + 1; k < Lk; k++)
                                bmask[(size_t)q * Lk + k] = neg_inf;
                        ggml_backend_tensor_set(ggml_graph_get_tensor(gf_b, "base_mask"), bmask.data(), 0,
                                                bmask.size() * sizeof(ggml_fp16_t));

                        if (ggml_backend_sched_graph_compute(ctx->sched, gf_b) == GGML_STATUS_SUCCESS) {
                            ggml_backend_tensor_get(ggml_graph_get_tensor(gf_b, "base_out"),
                                                    all_base_hidden.data() + (size_t)cursor * d_lm, 0,
                                                    (size_t)win_len * d_lm * sizeof(float));
                            ok = true;
                        }
                    }
                    ggml_free(ctx_b);
                    if (!ok) {
                        all_base_hidden.clear();
                        break;
                    }
                    base_n_past += win_len;
                }

                if (!all_base_hidden.empty()) {
                    vibevoice_dump_f32(dump_dir, "tts_base_lm_hidden_voice", all_base_hidden.data(),
                                       all_base_hidden.size());
                    if (verbosity >= 1)
                        fprintf(stderr,
                                "  base LM with voice KV (%d layers, %d ctx): windowed %d text embeddings + type\n",
                                base_n_layers, base_vsl, n_text);
                }
            }

            // Clean up temp base LM KV
            ggml_backend_buffer_free(base_kv_buf);
            ggml_free(base_kv_ctx);
        }
    }

    // 3. Allocate KV cache for autoregressive generation
    // Max frames: generous upper bound; EOS classifier will stop early
    int n_frames = std::max(12, (int)(text_ids.size() * 4.0f));
    n_frames = std::min(n_frames, 300);
    int voice_ctx = ctx->voice.tts_seq_len; // 0 if no voice loaded
    // The positive KV cache must budget *every* position written during
    // generation: the prefilled voice context, ALL text tokens, and up to
    // n_frames speech frames. In the voice/realtime path the interleaved loop
    // feeds the whole of text_ids in 5-token windows (each advancing n_past),
    // so the cache has to hold text_ids.size() text positions — not just
    // prefix_len, which here is only the first window (<=5 tokens). With the old
    // budget a long input whose EOS never fired would run speech to the full
    // n_frames and the dynamic-path K/V write at n_past would run past the
    // allocation (OOB write). Use max(prefix_len, text tokens) so both the
    // windowed (realtime/voice) and the prefilled (1.5B/7B base, where text is
    // not windowed) paths are covered. (Hardening related to issue #171; the
    // primary crash there was the Lk-bucket fast path — see run_lm_step below.)
    int text_kv = std::max(prefix_len, (int)text_ids.size());
    int max_ctx = voice_ctx + text_kv + n_frames + 16;

    const ggml_type tts_kv_type = GGML_TYPE_F32;
    if (!ctx->kv_k || ctx->kv_max_ctx < max_ctx || ctx->kv_k->type != tts_kv_type) {
        if (ctx->kv_ctx)
            ggml_free(ctx->kv_ctx);
        if (ctx->kv_buf)
            ggml_backend_buffer_free(ctx->kv_buf);
        if (ctx->kv_neg_ctx)
            ggml_free(ctx->kv_neg_ctx);
        if (ctx->kv_neg_buf)
            ggml_backend_buffer_free(ctx->kv_neg_buf);
        int hd = hp.head_dim, nkv = hp.n_kv_heads, nl = lm_n_layers;
        size_t k_size = (size_t)ggml_type_size(tts_kv_type) * hd * max_ctx * nkv * nl;
        // Positive KV cache
        ggml_init_params kp = {2 * ggml_tensor_overhead(), nullptr, true};
        ctx->kv_ctx = ggml_init(kp);
        ctx->kv_k = ggml_new_tensor_4d(ctx->kv_ctx, tts_kv_type, hd, max_ctx, nkv, nl);
        ctx->kv_v = ggml_new_tensor_4d(ctx->kv_ctx, tts_kv_type, hd, max_ctx, nkv, nl);
        ctx->kv_buf = ggml_backend_alloc_buffer(ctx->backend, 2 * k_size);
        uint8_t* base_pos = (uint8_t*)ggml_backend_buffer_get_base(ctx->kv_buf);
        ggml_backend_tensor_alloc(ctx->kv_buf, ctx->kv_k, base_pos);
        ggml_backend_tensor_alloc(ctx->kv_buf, ctx->kv_v, base_pos + k_size);
        // Negative KV cache (for CFG)
        ggml_init_params kp2 = {2 * ggml_tensor_overhead(), nullptr, true};
        ctx->kv_neg_ctx = ggml_init(kp2);
        ctx->kv_neg_k = ggml_new_tensor_4d(ctx->kv_neg_ctx, tts_kv_type, hd, max_ctx, nkv, nl);
        ctx->kv_neg_v = ggml_new_tensor_4d(ctx->kv_neg_ctx, tts_kv_type, hd, max_ctx, nkv, nl);
        ctx->kv_neg_buf = ggml_backend_alloc_buffer(ctx->backend, 2 * k_size);
        uint8_t* base_neg = (uint8_t*)ggml_backend_buffer_get_base(ctx->kv_neg_buf);
        ggml_backend_tensor_alloc(ctx->kv_neg_buf, ctx->kv_neg_k, base_neg);
        ggml_backend_tensor_alloc(ctx->kv_neg_buf, ctx->kv_neg_v, base_neg + k_size);
        ctx->kv_max_ctx = max_ctx;
        // Bucket graphs embed kv_k/kv_v pointers — invalidate when KV is reallocated.
        for (auto& bk : ctx->lm_buckets_pos) {
            if (bk.ctx) {
                ggml_free(bk.ctx);
                bk.ctx = nullptr;
            }
            bk.gf = nullptr;
        }
        for (auto& bk : ctx->lm_buckets_neg) {
            if (bk.ctx) {
                ggml_free(bk.ctx);
                bk.ctx = nullptr;
            }
            bk.gf = nullptr;
        }
        ctx->lm_active_bucket_pos = -1;
        ctx->lm_active_bucket_neg = -1;
    }
    ggml_backend_buffer_clear(ctx->kv_buf, 0);
    ggml_backend_buffer_clear(ctx->kv_neg_buf, 0);

    // Pre-fill KV caches from voice prompt if loaded
    int voice_offset = 0; // position offset for prompt tokens
    if (ctx->voice.tts_seq_len > 0 && has_tts_lm) {
        // Copy voice KV caches into the context KV caches
        // Voice tensors: voice.tts_lm.{layer}.{k,v} -> kv_k/kv_v at positions 0..tts_seq_len
        // Voice GGUF tensors: voice.tts_lm.{layer}.{k,v}
        // Stored from PyTorch [n_kv_heads, seq_len, head_dim] → ggml ne=[head_dim, seq_len, n_kv_heads]
        // KV cache: [head_dim, max_ctx, n_kv_heads, n_layers]
        // The voice tensor layout matches a slice of the KV cache: same ne[0..2], just ne[1] is smaller.
        // We can copy per-layer, writing to offset 0 of each layer.
        int vsl = ctx->voice.tts_seq_len;
        int hd = hp.head_dim;
        int nkv = hp.n_kv_heads;

        auto copy_voice_kv = [&](const char* prefix, ggml_tensor* dst_k, ggml_tensor* dst_v, int seq_len) {
            // src: [hd, seq_len, nkv] contiguous F16
            // dst: [hd, max_ctx, nkv, nl] — max_ctx > seq_len, so copy per-head
            size_t src_el_size = ggml_type_size(GGML_TYPE_F16);
            size_t dst_el_size = ggml_type_size(dst_k->type);
            size_t head_src_elems = (size_t)hd * seq_len;
            size_t head_src_bytes = head_src_elems * src_el_size;
            size_t head_dst_bytes = head_src_elems * dst_el_size;
            // Per-head stride MUST come from the destination tensor's real
            // ne[1] (== ctx->kv_max_ctx), not this call's local max_ctx. The
            // persistent KV cache is only reallocated when it needs to GROW
            // (see the kv_max_ctx < max_ctx guard above), so a short request
            // that follows a longer one REUSES the larger allocation whose
            // ne[1] > max_ctx. Using hd*max_ctx here would pack the voice
            // prompt heads too tightly, writing K/V at the wrong positions and
            // corrupting speaker conditioning for every request after a longer
            // one — the server "1st/2nd fine, 3rd garbage" leak (issue #171).
            // dst_k and dst_v share the same shape, so nb[2] is identical.
            size_t head_dst_stride = dst_k->nb[2]; // real per-head stride

            for (int il = 0; il < lm_n_layers; il++) {
                for (int kv_type = 0; kv_type < 2; kv_type++) {
                    char vname[128];
                    snprintf(vname, sizeof(vname), "voice.%s.%d.%s", prefix, il, kv_type == 0 ? "k" : "v");
                    auto it = ctx->voice.tensors.find(vname);
                    if (it == ctx->voice.tensors.end())
                        continue;
                    ggml_tensor* src = it->second;
                    ggml_tensor* dst = (kv_type == 0) ? dst_k : dst_v;

                    // Read entire source tensor
                    size_t src_bytes = ggml_nbytes(src);
                    std::vector<uint8_t> tmp(src_bytes);
                    ggml_backend_tensor_get(src, tmp.data(), 0, src_bytes);

                    // Copy per-head to account for different position strides
                    size_t layer_off = (size_t)il * dst->nb[3];
                    for (int ih = 0; ih < nkv; ih++) {
                        size_t src_head_off = (size_t)ih * head_src_bytes;
                        size_t dst_head_off = layer_off + (size_t)ih * head_dst_stride;
                        if (dst->type == GGML_TYPE_F32) {
                            std::vector<float> tmp_f32(head_src_elems);
                            const ggml_fp16_t* src_h = reinterpret_cast<const ggml_fp16_t*>(tmp.data() + src_head_off);
                            for (size_t i = 0; i < head_src_elems; i++)
                                tmp_f32[i] = ggml_fp16_to_fp32(src_h[i]);
                            ggml_backend_tensor_set(dst, tmp_f32.data(), dst_head_off, head_dst_bytes);
                        } else {
                            ggml_backend_tensor_set(dst, tmp.data() + src_head_off, dst_head_off, head_src_bytes);
                        }
                    }
                }
            }
        };

        copy_voice_kv("tts_lm", ctx->kv_k, ctx->kv_v, vsl);
        int neg_vsl = ctx->voice.neg_tts_seq_len;
        copy_voice_kv("neg_tts_lm", ctx->kv_neg_k, ctx->kv_neg_v, neg_vsl);
        voice_offset = vsl;
        if (verbosity >= 1)
            fprintf(stderr, "  pre-filled KV caches from voice prompt (%d tokens)\n", vsl);

        // Debug: dump first layer K cache content for verification
        if (dump_dir) {
            // Read first 5 positions of layer 0 from the KV cache
            // KV layout: [hd=64, max_ctx, nkv=2, nl=20], F16
            // Layer 0 starts at offset 0
            // Position t, head h: offset = h * hd * max_ctx * 2 + t * hd * 2 (bytes)
            size_t dump_pos = 5;
            size_t dump_size = (size_t)hd * dump_pos * ggml_type_size(ctx->kv_k->type);
            std::vector<uint8_t> kv_dump(dump_size);
            ggml_backend_tensor_get(ctx->kv_k, kv_dump.data(), 0, dump_size);
            std::vector<float> kv_f32(hd * dump_pos);
            if (ctx->kv_k->type == GGML_TYPE_F32) {
                memcpy(kv_f32.data(), kv_dump.data(), kv_f32.size() * sizeof(float));
            } else {
                for (size_t i = 0; i < kv_f32.size(); i++)
                    kv_f32[i] = ggml_fp16_to_fp32(reinterpret_cast<ggml_fp16_t*>(kv_dump.data())[i]);
            }
            vibevoice_dump_f32(dump_dir, "kv_cache_l0_h0_first5pos", kv_f32.data(), kv_f32.size());
        }
    }

    // §201: lazy-init a dedicated scheduler for LM step bucket graphs.
    // The main ctx->sched is used by pred head / DPM between LM steps, which
    // would reset allocs; a separate sched keeps bucket allocations stable.
    // One sched PER KV PATH (pos/neg): the CFG loop alternates the two every
    // frame, and two cached graphs on one sched dangle each other's buffer
    // pointers whenever the gallocr reallocs (see lm_step_sched declaration).
    auto lm_step_sched_lazy = [&](int kv_sel) -> ggml_backend_sched_t {
        if (ctx->lm_step_sched[kv_sel])
            return ctx->lm_step_sched[kv_sel];
        ggml_backend_t backends[2] = {ctx->backend, ctx->backend_cpu};
        int n_be = (ctx->backend && ctx->backend != ctx->backend_cpu) ? 2 : 1;
        ctx->lm_step_sched[kv_sel] = ggml_backend_sched_new(backends, nullptr, n_be, 65536, false, false);
        return ctx->lm_step_sched[kv_sel];
    };

    // §201: pick smallest bucket whose Lk >= needed_lk.
    auto lm_pick_bucket = [&](int needed_lk) -> int {
        using C = vibevoice_context;
        for (int i = 0; i < C::kLmNBuckets; i++)
            if (C::kLmBucketLks[i] >= needed_lk && C::kLmBucketLks[i] <= ctx->kv_max_ctx)
                return i;
        return -1;
    };

    // §201: build an LM step bucket graph with fixed Lk (topology invariant).
    // fixed_kv_len > 0: build with static Lk; positions/mask set at runtime.
    // arena_ctx: must be a persistent ggml_context (bucket's own ctx).
    auto build_lm_step_bucket_graph = [&](int kv_sel, int fixed_kv_len, ggml_context* arena_ctx) -> ggml_cgraph* {
        ggml_tensor* cur_kv_k = (kv_sel == 0) ? ctx->kv_k : ctx->kv_neg_k;
        ggml_tensor* cur_kv_v = (kv_sel == 0) ? ctx->kv_v : ctx->kv_neg_v;
        if (!cur_kv_k || !cur_kv_v)
            return nullptr;
        const int T = 1; // bucket graphs always decode one token
        const int Lk = fixed_kv_len;

        ggml_cgraph* gf = ggml_new_graph_custom(arena_ctx, 65536, false);

        ggml_tensor* emb_t = ggml_new_tensor_2d(arena_ctx, GGML_TYPE_F32, hp.d_lm, T);
        ggml_set_name(emb_t, "tts_step_in");
        ggml_set_input(emb_t);

        ggml_tensor* positions = ggml_new_tensor_1d(arena_ctx, GGML_TYPE_I32, T);
        ggml_set_name(positions, "tts_step_pos");
        ggml_set_input(positions);

        // Bucket mode always has a causal mask (tail slots must be -inf).
        ggml_tensor* causal_mask = ggml_new_tensor_2d(arena_ctx, GGML_TYPE_F16, Lk, T);
        ggml_set_name(causal_mask, "tts_step_mask");
        ggml_set_input(causal_mask);

        ggml_tensor* cur = emb_t;
        for (int il = 0; il < lm_n_layers; il++) {
            char p[64];
            snprintf(p, sizeof(p), "%s.layers.%d", lm_prefix, il);
            ggml_tensor* residual = cur;

            cur = ggml_rms_norm(arena_ctx, cur, 1e-6f);
            cur = ggml_mul(arena_ctx, cur, G(std::string(p) + ".attn_ln.weight"));

            {
                ggml_tensor* Q = ggml_mul_mat(arena_ctx, G(std::string(p) + ".attn.q_proj.weight"), cur);
                ggml_tensor* q_b = G(std::string(p) + ".attn.q_proj.bias");
                if (q_b)
                    Q = ggml_add(arena_ctx, Q, q_b);
                ggml_tensor* K = ggml_mul_mat(arena_ctx, G(std::string(p) + ".attn.k_proj.weight"), cur);
                ggml_tensor* k_b = G(std::string(p) + ".attn.k_proj.bias");
                if (k_b)
                    K = ggml_add(arena_ctx, K, k_b);
                ggml_tensor* V = ggml_mul_mat(arena_ctx, G(std::string(p) + ".attn.v_proj.weight"), cur);
                ggml_tensor* v_b = G(std::string(p) + ".attn.v_proj.bias");
                if (v_b)
                    V = ggml_add(arena_ctx, V, v_b);

                Q = ggml_reshape_3d(arena_ctx, Q, hp.head_dim, hp.n_heads, T);
                K = ggml_reshape_3d(arena_ctx, K, hp.head_dim, hp.n_kv_heads, T);
                V = ggml_reshape_3d(arena_ctx, V, hp.head_dim, hp.n_kv_heads, T);

                Q = ggml_rope_ext(arena_ctx, Q, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta,
                                  1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                K = ggml_rope_ext(arena_ctx, K, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta,
                                  1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

                ggml_tensor* K_perm = ggml_permute(arena_ctx, K, 0, 2, 1, 3);
                ggml_tensor* V_perm = ggml_permute(arena_ctx, V, 0, 2, 1, 3);

                // KV write via set_rows: position is runtime (from positions tensor).
                ggml_tensor* k_layer = ggml_view_3d(arena_ctx, cur_kv_k, hp.head_dim, cur_kv_k->ne[1], hp.n_kv_heads,
                                                    cur_kv_k->nb[1], cur_kv_k->nb[2], (size_t)il * cur_kv_k->nb[3]);
                ggml_tensor* v_layer = ggml_view_3d(arena_ctx, cur_kv_v, hp.head_dim, cur_kv_v->ne[1], hp.n_kv_heads,
                                                    cur_kv_v->nb[1], cur_kv_v->nb[2], (size_t)il * cur_kv_v->nb[3]);
                ggml_build_forward_expand(gf, ggml_set_rows(arena_ctx, k_layer, K_perm, positions));
                ggml_build_forward_expand(gf, ggml_set_rows(arena_ctx, v_layer, V_perm, positions));

                // KV read with fixed Lk (bucket size).
                ggml_tensor* Kfull =
                    ggml_cont(arena_ctx, ggml_view_3d(arena_ctx, cur_kv_k, hp.head_dim, Lk, hp.n_kv_heads,
                                                      cur_kv_k->nb[1], cur_kv_k->nb[2], (size_t)il * cur_kv_k->nb[3]));
                ggml_tensor* Vfull =
                    ggml_cont(arena_ctx, ggml_view_3d(arena_ctx, cur_kv_v, hp.head_dim, Lk, hp.n_kv_heads,
                                                      cur_kv_v->nb[1], cur_kv_v->nb[2], (size_t)il * cur_kv_v->nb[3]));

                Q = ggml_cont(arena_ctx, ggml_permute(arena_ctx, Q, 0, 2, 1, 3));
                float scale = 1.0f / sqrtf((float)hp.head_dim);
                ggml_tensor* attn_out =
                    vibevoice_sdpa(arena_ctx, Q, Kfull, Vfull, causal_mask, scale, vibevoice_tts_use_flash_attn());
                attn_out = ggml_reshape_2d(arena_ctx, attn_out, hp.d_lm, T);
                attn_out = ggml_mul_mat(arena_ctx, G(std::string(p) + ".attn.o_proj.weight"), attn_out);
                cur = ggml_add(arena_ctx, residual, attn_out);
            }

            residual = cur;
            cur = ggml_rms_norm(arena_ctx, cur, 1e-6f);
            cur = ggml_mul(arena_ctx, cur, G(std::string(p) + ".ffn_ln.weight"));
            ggml_tensor* ffn =
                core_ffn::swiglu(arena_ctx, cur, G(std::string(p) + ".ffn.gate.weight"),
                                 G(std::string(p) + ".ffn.up.weight"), G(std::string(p) + ".ffn.down.weight"));
            cur = ggml_add(arena_ctx, residual, ffn);
        }

        ggml_tensor* final_norm_w = G(std::string(lm_prefix) + ".norm.weight");
        if (final_norm_w) {
            cur = ggml_rms_norm(arena_ctx, cur, 1e-6f);
            cur = ggml_mul(arena_ctx, cur, final_norm_w);
        }

        ggml_set_name(cur, "tts_hidden_out");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);
        return gf;
    };

    // §201: get or build bucket graph for kv_sel (0=pos, 1=neg), bucket index idx.
    auto lm_get_or_build_bucket = [&](int kv_sel, int idx) -> ggml_cgraph* {
        auto& bk = (kv_sel == 0) ? ctx->lm_buckets_pos[idx] : ctx->lm_buckets_neg[idx];
        if (bk.gf)
            return bk.gf;
        bk.lk = vibevoice_context::kLmBucketLks[idx];
        bk.meta.assign(ctx->compute_meta.size(), 0);
        ggml_init_params ip = {bk.meta.size(), bk.meta.data(), true};
        bk.ctx = ggml_init(ip);
        if (!bk.ctx)
            return nullptr;
        bk.gf = build_lm_step_bucket_graph(kv_sel, bk.lk, bk.ctx);
        if (!bk.gf) {
            ggml_free(bk.ctx);
            bk.ctx = nullptr;
        }
        return bk.gf;
    };

    // Reuse the existing KV-cached decoder graph builder from ASR
    // (build_decoder_graph lambda is inside vibevoice_transcribe; let's inline a simpler version)
    // kv_sel: 0=positive (kv_k/kv_v), 1=negative (kv_neg_k/kv_neg_v)
    // Accumulators for run_lm_step sub-timing
    double lm_build_ms = 0, lm_alloc_ms = 0, lm_compute_ms = 0;
    int lm_step_count = 0;

    auto run_lm_step = [&](const float* embeds, int n_tokens, int n_past, std::vector<float>& hidden_out,
                           int kv_sel = 0) -> bool {
        auto t_build0 = std::chrono::high_resolution_clock::now();

        // §201: Lk-bucketed fast path for single-token decode. It caches a
        // fixed-topology graph per Lk bucket so the decode graph isn't rebuilt
        // every token. On GPU backends the bucket graph (ggml_set_rows KV write
        // + fixed-Lk ggml_cont reads) trips backend bugs that corrupt memory:
        // a SIGSEGV on Vulkan (RDNA4) and a "CUDA error: invalid argument" in
        // ggml_cuda_cpy on CUDA — both only for inputs long enough that
        // kv_max_ctx >= 512 makes a bucket eligible, which is why short inputs
        // looked fine and long ones crashed (issue #171). The dynamic path below
        // is correct on every backend (and validated on CPU with buckets too),
        // so restrict the fast path to the CPU backend by default. Override with
        // CRISPASR_VIBEVOICE_LM_BUCKETS=0/1 (forces off/on); the legacy
        // CRISPASR_VIBEVOICE_NO_LM_BUCKETS=1 still forces off.
        bool use_buckets = !(ctx->backend && ctx->backend != ctx->backend_cpu);
        if (const char* bk_env = std::getenv("CRISPASR_VIBEVOICE_LM_BUCKETS"))
            use_buckets = (bk_env[0] == '1');
        else if (std::getenv("CRISPASR_VIBEVOICE_NO_LM_BUCKETS"))
            use_buckets = false;
        if (use_buckets && n_tokens == 1 && (!dump_dir || !dump_dir[0])) {
            const int idx = lm_pick_bucket(n_past + 1);
            if (idx >= 0) {
                int& active_bk = (kv_sel == 0) ? ctx->lm_active_bucket_pos : ctx->lm_active_bucket_neg;
                // Only the graph most recently allocated on this sched has
                // valid buffer pointers — allocating a DIFFERENT bucket
                // reallocs the gallocr and frees the buffer the previously
                // cached graph points into. When switching buckets, rebuild
                // the incoming graph fresh so sched_split_graph never reads
                // a freed buffer (issue #171 use-after-free class). Bucket
                // switches are rare (KV growth crossing a bucket boundary,
                // or a new shorter request), so the rebuild cost is noise.
                if (active_bk != idx) {
                    auto& bk = (kv_sel == 0) ? ctx->lm_buckets_pos[idx] : ctx->lm_buckets_neg[idx];
                    if (bk.ctx) {
                        ggml_free(bk.ctx);
                        bk.ctx = nullptr;
                    }
                    bk.gf = nullptr;
                }
                ggml_cgraph* gf = lm_get_or_build_bucket(kv_sel, idx);
                if (gf) {
                    ggml_backend_sched_t step_sched = lm_step_sched_lazy(kv_sel);
                    if (!step_sched)
                        goto dynamic_path;
                    // Always reset+realloc — skipping this when active_bk==idx
                    // causes "illegal memory access" on CUDA (P100) because the
                    // gallocr's compute buffer state goes stale after ctx->sched
                    // runs other graphs between bucket calls (issue #184).
                    ggml_backend_sched_reset(step_sched);
                    if (!ggml_backend_sched_alloc_graph(step_sched, gf)) {
                        active_bk = -1;
                        goto dynamic_path;
                    }
                    active_bk = idx;
                    const int Lk = vibevoice_context::kLmBucketLks[idx];
                    int32_t pos = n_past;
                    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "tts_step_pos"), &pos, 0, sizeof(int32_t));
                    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "tts_step_in"), embeds, 0,
                                            (size_t)hp.d_lm * sizeof(float));
                    {
                        // Mask: positions [0..n_past] visible, [n_past+1..Lk-1] = -inf.
                        std::vector<ggml_fp16_t> mask(Lk, ggml_fp32_to_fp16(0.0f));
                        const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
                        for (int k = n_past + 1; k < Lk; k++)
                            mask[k] = neg_inf;
                        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "tts_step_mask"), mask.data(), 0,
                                                (size_t)Lk * sizeof(ggml_fp16_t));
                    }
                    auto t_compute0 = std::chrono::high_resolution_clock::now();
                    lm_build_ms += std::chrono::duration<double, std::milli>(t_compute0 - t_build0).count();
                    if (ggml_backend_sched_graph_compute(step_sched, gf) != GGML_STATUS_SUCCESS)
                        return false;
                    auto t_compute1 = std::chrono::high_resolution_clock::now();
                    lm_compute_ms += std::chrono::duration<double, std::milli>(t_compute1 - t_compute0).count();
                    lm_step_count++;
                    hidden_out.resize(hp.d_lm);
                    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "tts_hidden_out"), hidden_out.data(), 0,
                                            hp.d_lm * sizeof(float));
                    return true;
                }
            }
        }
    dynamic_path:;

        ggml_tensor* cur_kv_k = (kv_sel == 0) ? ctx->kv_k : ctx->kv_neg_k;
        ggml_tensor* cur_kv_v = (kv_sel == 0) ? ctx->kv_v : ctx->kv_neg_v;
        if (!cur_kv_k || !cur_kv_v)
            return false;
        size_t mem = ctx->compute_meta.size();
        ggml_init_params ip = {mem, ctx->compute_meta.data(), true};
        ggml_context* ctx0 = ggml_init(ip);
        const ggml_context_ptr ctx0_owner(ctx0);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 65536, false);

        ggml_tensor* emb_t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.d_lm, n_tokens);
        ggml_set_name(emb_t, "tts_step_in");
        ggml_set_input(emb_t);

        ggml_tensor* positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_name(positions, "tts_step_pos");
        ggml_set_input(positions);

        ggml_tensor* causal_mask = nullptr;
        if (n_tokens > 1) {
            causal_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_past + n_tokens, n_tokens);
            ggml_set_name(causal_mask, "tts_step_mask");
            ggml_set_input(causal_mask);
        }

        ggml_tensor* cur = emb_t;
        for (int il = 0; il < lm_n_layers; il++) {
            char p[64];
            snprintf(p, sizeof(p), "%s.layers.%d", lm_prefix, il);
            ggml_tensor* residual = cur;

            cur = ggml_rms_norm(ctx0, cur, 1e-6f);
            cur = ggml_mul(ctx0, cur, G(std::string(p) + ".attn_ln.weight"));

            {
                int T_cur = n_tokens;
                int Lk = n_past + T_cur;

                ggml_tensor* Q = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.q_proj.weight"), cur);
                ggml_tensor* q_b = G(std::string(p) + ".attn.q_proj.bias");
                if (q_b)
                    Q = ggml_add(ctx0, Q, q_b);
                ggml_tensor* K = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.k_proj.weight"), cur);
                ggml_tensor* k_b = G(std::string(p) + ".attn.k_proj.bias");
                if (k_b)
                    K = ggml_add(ctx0, K, k_b);
                ggml_tensor* V = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.v_proj.weight"), cur);
                ggml_tensor* v_b = G(std::string(p) + ".attn.v_proj.bias");
                if (v_b)
                    V = ggml_add(ctx0, V, v_b);

                Q = ggml_reshape_3d(ctx0, Q, hp.head_dim, hp.n_heads, T_cur);
                K = ggml_reshape_3d(ctx0, K, hp.head_dim, hp.n_kv_heads, T_cur);
                V = ggml_reshape_3d(ctx0, V, hp.head_dim, hp.n_kv_heads, T_cur);

                Q = ggml_rope_ext(ctx0, Q, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f,
                                  0.0f, 1.0f, 0.0f, 0.0f);
                K = ggml_rope_ext(ctx0, K, positions, nullptr, hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f,
                                  0.0f, 1.0f, 0.0f, 0.0f);

                ggml_tensor* K_perm = ggml_permute(ctx0, K, 0, 2, 1, 3);
                ggml_tensor* V_perm = ggml_permute(ctx0, V, 0, 2, 1, 3);
                ggml_tensor* k_view =
                    ggml_view_4d(ctx0, cur_kv_k, hp.head_dim, T_cur, hp.n_kv_heads, 1, cur_kv_k->nb[1], cur_kv_k->nb[2],
                                 cur_kv_k->nb[3], (size_t)il * cur_kv_k->nb[3] + (size_t)n_past * cur_kv_k->nb[1]);
                ggml_tensor* v_view =
                    ggml_view_4d(ctx0, cur_kv_v, hp.head_dim, T_cur, hp.n_kv_heads, 1, cur_kv_v->nb[1], cur_kv_v->nb[2],
                                 cur_kv_v->nb[3], (size_t)il * cur_kv_v->nb[3] + (size_t)n_past * cur_kv_v->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, K_perm, k_view));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, V_perm, v_view));

                ggml_tensor* Kfull =
                    ggml_cont(ctx0, ggml_view_3d(ctx0, cur_kv_k, hp.head_dim, Lk, hp.n_kv_heads, cur_kv_k->nb[1],
                                                 cur_kv_k->nb[2], (size_t)il * cur_kv_k->nb[3]));
                ggml_tensor* Vfull =
                    ggml_cont(ctx0, ggml_view_3d(ctx0, cur_kv_v, hp.head_dim, Lk, hp.n_kv_heads, cur_kv_v->nb[1],
                                                 cur_kv_v->nb[2], (size_t)il * cur_kv_v->nb[3]));

                Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));
                float scale = 1.0f / sqrtf((float)hp.head_dim);
                ggml_tensor* attn_out =
                    vibevoice_sdpa(ctx0, Q, Kfull, Vfull, causal_mask, scale, vibevoice_tts_use_flash_attn());
                attn_out = ggml_reshape_2d(ctx0, attn_out, hp.d_lm, T_cur);
                attn_out = ggml_mul_mat(ctx0, G(std::string(p) + ".attn.o_proj.weight"), attn_out);
                cur = ggml_add(ctx0, residual, attn_out);
            }

            residual = cur;
            cur = ggml_rms_norm(ctx0, cur, 1e-6f);
            cur = ggml_mul(ctx0, cur, G(std::string(p) + ".ffn_ln.weight"));
            ggml_tensor* ffn =
                core_ffn::swiglu(ctx0, cur, G(std::string(p) + ".ffn.gate.weight"),
                                 G(std::string(p) + ".ffn.up.weight"), G(std::string(p) + ".ffn.down.weight"));
            cur = ggml_add(ctx0, residual, ffn);
        }

        // Final norm (hidden states, no LM head)
        // Realtime model's base LM (4 layers) has no final norm — output goes directly to TTS LM
        ggml_tensor* final_norm_w = G(std::string(lm_prefix) + ".norm.weight");
        if (final_norm_w) {
            cur = ggml_rms_norm(ctx0, cur, 1e-6f);
            cur = ggml_mul(ctx0, cur, final_norm_w);
        }

        // Take last token only
        if (n_tokens > 1)
            cur = ggml_view_1d(ctx0, cur, hp.d_lm, (size_t)(n_tokens - 1) * hp.d_lm * sizeof(float));

        ggml_set_name(cur, "tts_hidden_out");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);

        // Run
        auto t_alloc0 = std::chrono::high_resolution_clock::now();
        lm_build_ms += std::chrono::duration<double, std::milli>(t_alloc0 - t_build0).count();

        ggml_backend_sched_reset(ctx->sched);
        if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
            return false;

        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "tts_step_in"), embeds, 0,
                                (size_t)hp.d_lm * n_tokens * sizeof(float));

        std::vector<int32_t> pos(n_tokens);
        for (int i = 0; i < n_tokens; i++)
            pos[i] = n_past + i;
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "tts_step_pos"), pos.data(), 0, pos.size() * sizeof(int32_t));

        if (n_tokens > 1) {
            int Lk = n_past + n_tokens;
            std::vector<ggml_fp16_t> mask((size_t)n_tokens * Lk, ggml_fp32_to_fp16(0.0f));
            ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
            for (int q = 0; q < n_tokens; q++)
                for (int k = n_past + q + 1; k < Lk; k++)
                    mask[(size_t)q * Lk + k] = neg_inf;
            ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "tts_step_mask"), mask.data(), 0,
                                    mask.size() * sizeof(ggml_fp16_t));
        }

        auto t_compute0 = std::chrono::high_resolution_clock::now();
        lm_alloc_ms += std::chrono::duration<double, std::milli>(t_compute0 - t_alloc0).count();

        if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS)
            return false;

        auto t_compute1 = std::chrono::high_resolution_clock::now();
        lm_compute_ms += std::chrono::duration<double, std::milli>(t_compute1 - t_compute0).count();
        lm_step_count++;

        hidden_out.resize(hp.d_lm);
        ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "tts_hidden_out"), hidden_out.data(), 0,
                                hp.d_lm * sizeof(float));
        return true;
    };

    // 4. Prefill prompt through LM (fills KV cache)
    // 4. Interleaved text/speech window processing (matching official pipeline)
    // TTS_TEXT_WINDOW_SIZE=5, TTS_SPEECH_WINDOW_SIZE=6
    const int TEXT_WINDOW = 5;
    const int SPEECH_WINDOW = 6;
    int text_cursor = 0; // how many text tokens processed so far
    int n_past = voice_offset;
    // Negative KV cache always has the IMAGE_PAD prefill at pos 0 (see prefill block above),
    // regardless of voice mode. Speech frames are appended starting at pos 1.
    int neg_n_past = has_tts_lm ? 1 : 0;
    std::vector<float> hidden;

    // Initial negative condition for CFG. Per the official
    // microsoft/VibeVoice modeling_vibevoice_streaming_inference.py the negative path is
    // PREFILLED ONCE with a single <|image_pad|> token (no past KV) and is NEVER updated
    // by text windows — only by speech frames. We therefore recompute that prefill
    // here (deterministic, identical to what voice.neg_lm/voice.neg_tts_lm cache).
    //
    // Recipe:
    //   1. neg_base_pad_hidden = neg base LM forward(IMAGE_PAD at pos 0, no past KV)
    //   2. neg_prefill_input   = neg_base_pad_hidden + tts_input_types[1]
    //   3. neg_condition       = neg TTS LM forward(neg_prefill_input at pos 0, no past KV).last
    std::vector<float> neg_condition(d_lm, 0.0f);
    if (has_tts_lm) {
        const int32_t IMAGE_PAD = 151655;
        int32_t pad_id = IMAGE_PAD;
        // 1. Run the negative base LM prefill (1 IMAGE_PAD token, no past KV, no final norm).
        //    Realtime base LM has no final norm — pass has_final_norm=false. We do not need
        //    to persist the base LM negative KV (it is never re-attended to in the inner loop).
        auto pad_emb = run_token_embedding_lookup(ctx, &pad_id, 1);
        std::vector<float> neg_base_pad_hidden =
            run_qwen2_prefill_no_kv(ctx, pad_emb.data(), 1, "lm", hp.n_lm_layers, /*has_final_norm=*/false,
                                    /*all_positions=*/true);
        if ((int)neg_base_pad_hidden.size() != d_lm) {
            fprintf(stderr, "vibevoice TTS: neg base prefill failed\n");
            return nullptr;
        }
        // 2. Build TTS LM prefill input. The official forward_tts_lm replaces the input
        //    embedding tail with lm_last_hidden_state, then adds tts_input_types[1] for text.
        //    For a 1-token input the entire embedding is replaced; tts_emb(IMAGE_PAD) is unused.
        std::vector<float> neg_prefill_input(d_lm);
        for (int j = 0; j < d_lm; j++)
            neg_prefill_input[j] = neg_base_pad_hidden[j] + text_type_emb[j];
        // 3. Run TTS LM prefill via run_lm_step at pos 0 with kv_sel=1 — this both returns
        //    the last hidden (= initial neg_condition) AND writes the K, V at pos 0 of the
        //    negative KV cache. In with-voice mode this overwrites the value loaded from
        //    voice.neg_tts_lm.{k,v} with a recomputed-from-weights equivalent (same input
        //    → same output modulo F16 rounding); in no-voice mode this initialises the
        //    cache that subsequent speech frames need to attend to.
        if (!run_lm_step(neg_prefill_input.data(), 1, 0, neg_condition, /*kv_sel=*/1)) {
            fprintf(stderr, "vibevoice TTS: neg TTS LM prefill failed\n");
            return nullptr;
        }
        if (verbosity >= 2 || crispasr_env::get("CRISPASR_VIBEVOICE_TTS_TRACE")) {
            float rms = sqrtf(
                std::inner_product(neg_condition.begin(), neg_condition.end(), neg_condition.begin(), 0.0f) / d_lm);
            fprintf(stderr, "  neg_condition prefill (IMAGE_PAD): rms=%.4f\n", rms);
        }
    }

    // Process a text window: ONLY the positive path is advanced. The negative path is
    // never updated by text windows (matches the official inference loop in
    // modeling_vibevoice_streaming_inference.py).
    auto process_text_window = [&](int cursor, int win_len) -> bool {
        if (win_len <= 0)
            return true;

        // Build input: base_hidden[cursor:cursor+win_len] + type_emb[1]
        std::vector<float> win_embeds((size_t)win_len * d_lm, 0.0f);
        if (!all_base_hidden.empty()) {
            memcpy(win_embeds.data(), all_base_hidden.data() + (size_t)cursor * d_lm,
                   (size_t)win_len * d_lm * sizeof(float));
        }
        for (int i = 0; i < win_len; i++)
            for (int j = 0; j < d_lm; j++)
                win_embeds[(size_t)i * d_lm + j] += text_type_emb[j];

        // Run TTS LM (positive path) ONLY.
        if (!run_lm_step(win_embeds.data(), win_len, n_past, hidden, 0))
            return false;
        n_past += win_len;
        return true;
    };

    bool dumped_prefill_hidden = false;
    if (!has_voice && !has_tts_lm) {
        // Base model (no TTS LM), no voice: use the chat-template prefix as the full
        // prefill. This path is for the 1.5B/7B models which don't have a separate TTS LM.
        if (verbosity >= 1)
            fprintf(stderr, "vibevoice TTS (no-voice, base-lm only): prefilling chat template (%d tokens)\n",
                    prefix_len);
        if (!run_lm_step(prefix_embeds.data(), prefix_len, 0, hidden, /*kv_sel=*/0)) {
            fprintf(stderr, "vibevoice TTS: no-voice TTS LM prefill failed\n");
            return nullptr;
        }
        n_past = prefix_len;
        text_cursor = (int)text_ids.size();
        vibevoice_dump_f32(dump_dir, "tts_prefill_hidden", hidden.data(), hidden.size());
        dumped_prefill_hidden = true;
    }
    // For Realtime (has_tts_lm), no voice: n_past=0, text_cursor=0, all_base_hidden set above.
    // The interleaved text-window loop below processes text in windows exactly like voice mode.
    vibevoice_dump_f32(dump_dir, "tts_neg_condition_frame0", neg_condition.data(), neg_condition.size());

    const auto t_prefill_done = std::chrono::high_resolution_clock::now();
    if (verbosity >= 1)
        fprintf(stderr, "vibevoice TTS: generating frames with text/speech interleaving...\n");

    // 5. Autoregressive frame generation
    ddim_schedule sched = make_ddim_schedule(num_steps);
    float scaling_factor = 0.196f, bias_factor = -0.049f;
    {
        auto* sf = G("speech_scaling_factor");
        auto* bf = G("speech_bias_factor");
        if (sf)
            ggml_backend_tensor_get(sf, &scaling_factor, 0, sizeof(float));
        if (bf)
            ggml_backend_tensor_get(bf, &bias_factor, 0, sizeof(float));
        if (verbosity >= 2 || crispasr_env::get("CRISPASR_VIBEVOICE_TTS_TRACE"))
            fprintf(stderr, "  speech_scaling=%g speech_bias=%g  (sf=%p bf=%p)\n", scaling_factor, bias_factor,
                    (void*)sf, (void*)bf);
    }

    // Extract speech type embedding (type=0) for AR feedback
    std::vector<float> speech_type_emb(d_lm, 0.0f);
    if (has_tts_lm) {
        ggml_tensor* type_w = G("tts_types.weight");
        if (type_w) {
            size_t mem = ctx->compute_meta.size();
            ggml_init_params ip3 = {mem, ctx->compute_meta.data(), true};
            ggml_context* ctx3 = ggml_init(ip3);
            const ggml_context_ptr ctx3_owner(ctx3);
            ggml_cgraph* gf3 = ggml_new_graph_custom(ctx3, 256, false);
            int32_t type_id = 0; // speech
            ggml_tensor* idx = ggml_new_tensor_1d(ctx3, GGML_TYPE_I32, 1);
            ggml_set_name(idx, "stype_idx");
            ggml_set_input(idx);
            ggml_tensor* row = ggml_get_rows(ctx3, type_w, idx);
            ggml_set_name(row, "stype_emb");
            ggml_set_output(row);
            ggml_build_forward_expand(gf3, row);
            ggml_backend_sched_reset(ctx->sched);
            if (ggml_backend_sched_alloc_graph(ctx->sched, gf3)) {
                ggml_backend_tensor_set(ggml_graph_get_tensor(gf3, "stype_idx"), &type_id, 0, sizeof(int32_t));
                if (ggml_backend_sched_graph_compute(ctx->sched, gf3) == GGML_STATUS_SUCCESS)
                    ggml_backend_tensor_get(ggml_graph_get_tensor(gf3, "stype_emb"), speech_type_emb.data(), 0,
                                            d_lm * sizeof(float));
            }
        }
    }

    std::vector<float> all_latents;
    mt19937_state rng;
    {
        uint32_t seed = 42;
        if (const char* sv = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_SEED")) {
            seed = (uint32_t)strtoul(sv, nullptr, 0);
        }
        if (ctx->params.seed != 0)
            seed = ctx->params.seed;
        mt19937_seed(rng, seed);
    }

    std::vector<float> preloaded_noise;
    const char* noise_file = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_NOISE");
    if (noise_file && noise_file[0]) {
        FILE* nf = fopen(noise_file, "rb");
        if (nf) {
            fseek(nf, 0, SEEK_END);
            size_t nb = (size_t)ftell(nf);
            fseek(nf, 0, SEEK_SET);
            preloaded_noise.resize(nb / sizeof(float));
            size_t rd = fread(preloaded_noise.data(), sizeof(float), preloaded_noise.size(), nf);
            fclose(nf);
            (void)rd;
        }
    }

    int total_frames = 0;
    bool finished = false;
    int trace_frame = -1;
    if (const char* tf = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_TRACE_FRAME"))
        trace_frame = atoi(tf);
    double bench_sum_diff = 0, bench_sum_lm = 0;
    int bench_frames = 0;

    while (!finished && total_frames < n_frames) {
        if (text_cursor < (int)text_ids.size()) {
            int next_win = std::min((int)text_ids.size() - text_cursor, TEXT_WINDOW);
            if (verbosity >= 1)
                fprintf(stderr, "  text window: %d tokens (cursor %d/%d), pos %d\n", next_win, text_cursor,
                        (int)text_ids.size(), n_past);
            if (!process_text_window(text_cursor, next_win)) {
                fprintf(stderr, "vibevoice TTS: text window failed at cursor %d\n", text_cursor);
                return nullptr;
            }
            text_cursor += next_win;
            if (!dumped_prefill_hidden) {
                vibevoice_dump_f32(dump_dir, "tts_prefill_hidden", hidden.data(), hidden.size());
                dumped_prefill_hidden = true;
            }
        }
        if (hidden.empty()) {
            fprintf(stderr, "vibevoice TTS: no positive TTS condition available\n");
            return nullptr;
        }

        // Generate SPEECH_WINDOW frames
        int frames_this_window = std::min(SPEECH_WINDOW, n_frames - total_frames);

        for (int si = 0; si < frames_this_window; si++) {
            int fi = total_frames + si;
            // The rest of the window after the end of speech is not part of the audio.
            if (finished && !crispasr_env::get("CRISPASR_VIBEVOICE_TTS_DUMP_PERFRAME"))
                break;
            const bool append_audio_frame = !finished;
            auto t_frame_start = std::chrono::high_resolution_clock::now();
            if (verbosity >= 1 && (fi == 0 || (fi + 1) % 5 == 0 || fi == n_frames - 1))
                fprintf(stderr, "  frame %d/%d...\n", fi + 1, n_frames);

            // a. Run diffusion with Classifier-Free Guidance (CFG) using DPM-Solver++
            std::vector<float> z(vae_dim);
            std::vector<float> prev_x0(vae_dim, 0.0f);
            if (!preloaded_noise.empty() && (size_t)(fi + 1) * vae_dim <= preloaded_noise.size()) {
                memcpy(z.data(), preloaded_noise.data() + (size_t)fi * vae_dim, vae_dim * sizeof(float));
            } else {
                fill_gaussian_noise(z.data(), vae_dim, rng);
            }
            if (fi == 0)
                vibevoice_dump_f32(dump_dir, "tts_noise_frame0", z.data(), z.size());
            // Per-frame conditions/noise dump (VIBEVOICE_TTS_DUMP_PERFRAME=1).
            if (crispasr_env::get("CRISPASR_VIBEVOICE_TTS_DUMP_PERFRAME")) {
                char nm[64];
                snprintf(nm, sizeof(nm), "perframe_pos_cond_f%03d", fi);
                vibevoice_dump_f32(dump_dir, nm, hidden.data(), hidden.size());
                snprintf(nm, sizeof(nm), "perframe_neg_cond_f%03d", fi);
                vibevoice_dump_f32(dump_dir, nm, neg_condition.data(), neg_condition.size());
                snprintf(nm, sizeof(nm), "perframe_noise_f%03d", fi);
                vibevoice_dump_f32(dump_dir, nm, z.data(), z.size());
            }

            for (int step = 0; step < num_steps; step++) {
                float t = (float)sched.timesteps[step];
                std::vector<float> t_sin(256);
                compute_sinusoidal_embed(t, t_sin.data(), 256);

                // Run prediction head with BOTH conditions (batched as 2 frames)
                // Frame 0 = positive condition (text-conditioned)
                // Frame 1 = negative condition (unconditional)
                ggml_cgraph* gf = get_pred_head_graph(ctx, 2);
                ggml_backend_sched_t psched = get_pred_head_sched(ctx);
                ggml_backend_sched_reset(psched);
                if (!ggml_backend_sched_alloc_graph(psched, gf))
                    return nullptr;

                // Noisy input: same z for both conditions [vae_dim, 2]
                std::vector<float> z_pair(vae_dim * 2);
                memcpy(z_pair.data(), z.data(), vae_dim * sizeof(float));
                memcpy(z_pair.data() + vae_dim, z.data(), vae_dim * sizeof(float));
                ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "pred_noisy"), z_pair.data(), 0,
                                        vae_dim * 2 * sizeof(float));
                ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "pred_t_sin"), t_sin.data(), 0, 256 * sizeof(float));

                // Conditions: [d_lm, 2] — positive then negative
                std::vector<float> cond_pair((size_t)d_lm * 2);
                memcpy(cond_pair.data(), hidden.data(), d_lm * sizeof(float));
                memcpy(cond_pair.data() + d_lm, neg_condition.data(), d_lm * sizeof(float));
                ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "pred_condition"), cond_pair.data(), 0,
                                        (size_t)d_lm * 2 * sizeof(float));

                if (ggml_backend_sched_graph_compute(psched, gf) != GGML_STATUS_SUCCESS)
                    return nullptr;

                // Read both predictions [vae_dim, 2]
                std::vector<float> v_both(vae_dim * 2);
                ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "pred_output"), v_both.data(), 0,
                                        vae_dim * 2 * sizeof(float));

                // CFG interpolation: v = uncond + cfg_scale * (cond - uncond)
                std::vector<float> v_cfg(vae_dim);
                for (int i = 0; i < vae_dim; i++) {
                    float v_cond = v_both[i];             // positive
                    float v_uncond = v_both[vae_dim + i]; // negative
                    v_cfg[i] = v_uncond + cfg_scale * (v_cond - v_uncond);
                }
                if (fi == 0 && step == 0)
                    vibevoice_dump_f32(dump_dir, "tts_v_cfg_step0", v_cfg.data(), v_cfg.size());
                // Per-frame step-0 v_cfg dump (VIBEVOICE_TTS_DUMP_PERFRAME=1).
                if (step == 0 && crispasr_env::get("CRISPASR_VIBEVOICE_TTS_DUMP_PERFRAME")) {
                    char nm[64];
                    snprintf(nm, sizeof(nm), "perframe_v_cfg_step0_f%03d", fi);
                    vibevoice_dump_f32(dump_dir, nm, v_cfg.data(), v_cfg.size());
                }
                if (fi == trace_frame) {
                    char nm[96];
                    snprintf(nm, sizeof(nm), "trace_f%03d_v_cfg_s%02d", fi, step);
                    vibevoice_dump_f32(dump_dir, nm, v_cfg.data(), v_cfg.size());
                    snprintf(nm, sizeof(nm), "trace_f%03d_z_before_s%02d", fi, step);
                    vibevoice_dump_f32(dump_dir, nm, z.data(), z.size());
                }

                // Convert v-prediction to x0 prediction
                int t_cur = sched.timesteps[step];
                std::vector<float> x0(vae_dim);
                v_to_x0(z.data(), v_cfg.data(), x0.data(), vae_dim, sched.alphas_cumprod[t_cur]);
                if (fi == trace_frame) {
                    char nm[96];
                    snprintf(nm, sizeof(nm), "trace_f%03d_x0_s%02d", fi, step);
                    vibevoice_dump_f32(dump_dir, nm, x0.data(), x0.size());
                }

                // DPM-Solver++ update
                bool is_last = (step == num_steps - 1);
                bool use_first_order = (step == 0 || is_last); // lower_order_final=true
                if (use_first_order) {
                    dpm_first_order(sched, step, z.data(), x0.data(), vae_dim);
                } else {
                    dpm_second_order(sched, step, z.data(), x0.data(), prev_x0.data(), step - 1, vae_dim);
                }
                if (fi == trace_frame) {
                    char nm[96];
                    snprintf(nm, sizeof(nm), "trace_f%03d_z_after_s%02d", fi, step);
                    vibevoice_dump_f32(dump_dir, nm, z.data(), z.size());
                }
                prev_x0 = x0;
            }

            if (append_audio_frame)
                all_latents.insert(all_latents.end(), z.begin(), z.end());
            if (fi == 0) {
                vibevoice_dump_f32(dump_dir, "tts_latent_frame0", z.data(), z.size());
            }
            if (crispasr_env::get("CRISPASR_VIBEVOICE_TTS_DUMP_PERFRAME")) {
                char nm[64];
                snprintf(nm, sizeof(nm), "perframe_latent_f%03d", fi);
                vibevoice_dump_f32(dump_dir, nm, z.data(), z.size());
            }

            auto t_diff_end = std::chrono::high_resolution_clock::now();

            // b. Feed generated latent back through acoustic connector → LM embedding
            auto speech_embed = run_connector_stage(ctx, "at_conn", z.data(), 1, vae_dim);
            if (speech_embed.empty()) {
                fprintf(stderr, "vibevoice TTS: connector failed at frame %d\n", fi);
                return nullptr;
            }
            if (fi == 0) {
                vibevoice_dump_f32(dump_dir, "tts_acoustic_embed_frame0", speech_embed.data(), speech_embed.size());
            }
            if (crispasr_env::get("CRISPASR_VIBEVOICE_TTS_DUMP_PERFRAME")) {
                char nm[64];
                snprintf(nm, sizeof(nm), "perframe_acoustic_embed_f%03d", fi);
                vibevoice_dump_f32(dump_dir, nm, speech_embed.data(), speech_embed.size());
            }

            // c. Add speech type embedding (type=0) and feed to TTS LM
            if (has_tts_lm) {
                for (int j = 0; j < d_lm; j++)
                    speech_embed[j] += speech_type_emb[j];
            }

            // Safety net: never let the autoregressive KV writes run past the
            // allocated cache. With the corrected max_ctx above this should not
            // trigger, but a hard stop here turns any residual miscount into a
            // graceful truncation (keep the audio generated so far) instead of
            // the OOB KV write that crashed before (issue #171). Both the
            // positive (n_past) and negative (neg_n_past) paths advance by one
            // per frame, so guard both.
            if (n_past + 1 > ctx->kv_max_ctx || neg_n_past + 1 > ctx->kv_max_ctx) {
                if (verbosity >= 1)
                    fprintf(stderr, "  KV cache limit reached (n_past=%d/%d) — stopping at frame %d\n", n_past,
                            ctx->kv_max_ctx, fi);
                finished = true;
            }
            if (fi < n_frames - 1 && !finished) { // skip last frame's LM step
                // Update positive path
                if (!run_lm_step(speech_embed.data(), 1, n_past, hidden, 0)) {
                    fprintf(stderr, "vibevoice TTS: LM step failed at frame %d\n", fi);
                    return nullptr;
                }
                // Update negative path (same speech embed, different KV cache)
                std::vector<float> neg_hidden_update;
                if (!run_lm_step(speech_embed.data(), 1, neg_n_past, neg_hidden_update, 1)) {
                    fprintf(stderr, "vibevoice TTS: neg LM step failed at frame %d\n", fi);
                    return nullptr;
                }
                neg_condition = neg_hidden_update;
                n_past++;
                neg_n_past++;

                // EOS classifier: official BinaryClassifier is
                // sigmoid(fc2(relu(fc1(hidden)))) > 0.5.
                ggml_tensor* eos_fc1_w = G("tts_eos.fc1.weight");
                ggml_tensor* eos_fc1_b = G("tts_eos.fc1.bias");
                ggml_tensor* eos_fc2_w = G("tts_eos.fc2.weight");
                ggml_tensor* eos_fc2_b = G("tts_eos.fc2.bias");
                if (eos_fc1_w && eos_fc2_w) {
                    // Run EOS classifier via small ggml graph
                    size_t mem2 = ctx->compute_meta.size();
                    ggml_init_params ip_e = {mem2, ctx->compute_meta.data(), true};
                    ggml_context* ctx_e = ggml_init(ip_e);
                    const ggml_context_ptr ctx_e_owner(ctx_e);
                    ggml_cgraph* gf_e = ggml_new_graph_custom(ctx_e, 256, false);
                    ggml_tensor* h_in = ggml_new_tensor_1d(ctx_e, GGML_TYPE_F32, d_lm);
                    ggml_set_name(h_in, "eos_in");
                    ggml_set_input(h_in);
                    ggml_tensor* e = ggml_mul_mat(ctx_e, eos_fc1_w, h_in);
                    if (eos_fc1_b)
                        e = ggml_add(ctx_e, e, eos_fc1_b);
                    e = ggml_relu(ctx_e, e);
                    e = ggml_mul_mat(ctx_e, eos_fc2_w, e);
                    if (eos_fc2_b)
                        e = ggml_add(ctx_e, e, eos_fc2_b);
                    ggml_set_name(e, "eos_out");
                    ggml_set_output(e);
                    ggml_build_forward_expand(gf_e, e);
                    ggml_backend_sched_reset(ctx->sched);
                    if (ggml_backend_sched_alloc_graph(ctx->sched, gf_e)) {
                        ggml_backend_tensor_set(ggml_graph_get_tensor(gf_e, "eos_in"), hidden.data(), 0,
                                                d_lm * sizeof(float));
                        if (ggml_backend_sched_graph_compute(ctx->sched, gf_e) == GGML_STATUS_SUCCESS) {
                            float eos_logit = 0;
                            ggml_backend_tensor_get(ggml_graph_get_tensor(gf_e, "eos_out"), &eos_logit, 0,
                                                    sizeof(float));
                            float eos_prob = 1.0f / (1.0f + expf(-eos_logit)); // sigmoid
                            if (crispasr_env::get("CRISPASR_VIBEVOICE_TTS_DUMP_PERFRAME")) {
                                char nm[64];
                                snprintf(nm, sizeof(nm), "perframe_eos_logit_f%03d", fi);
                                vibevoice_dump_f32(dump_dir, nm, &eos_logit, 1);
                                snprintf(nm, sizeof(nm), "perframe_eos_prob_f%03d", fi);
                                vibevoice_dump_f32(dump_dir, nm, &eos_prob, 1);
                            }
                            if (eos_prob > 0.5f) {
                                if (verbosity >= 1)
                                    fprintf(stderr, "  EOS at frame %d (prob=%.3f)\n", fi, eos_prob);
                                finished = true;
                            }
                        }
                    }
                }
            }
            // Per-frame timing accumulation
            if (crispasr_env::get("CRISPASR_VIBEVOICE_BENCH")) {
                auto t_frame_end = std::chrono::high_resolution_clock::now();
                double diff_ms = std::chrono::duration<double, std::milli>(t_diff_end - t_frame_start).count();
                double rest_ms = std::chrono::duration<double, std::milli>(t_frame_end - t_diff_end).count();
                bench_sum_diff += diff_ms;
                bench_sum_lm += rest_ms;
                bench_frames++;
                if (fi == 0 || finished) {
                    fprintf(stderr,
                            "  BENCH[%d frames]: diffusion=%.0fms/frame (%.0fms total), LM+conn+eos=%.0fms/frame "
                            "(%.0fms total)\n",
                            bench_frames, bench_sum_diff / bench_frames, bench_sum_diff, bench_sum_lm / bench_frames,
                            bench_sum_lm);
                }
            }
        } // end speech frame loop

        total_frames += frames_this_window;

    } // end text/speech interleave loop

    if (const char* latent_file = crispasr_env::get("CRISPASR_VIBEVOICE_TTS_LATENTS")) {
        std::vector<float> override_latents;
        if (!vibevoice_load_f32_file(latent_file, override_latents) || override_latents.empty() ||
            (override_latents.size() % (size_t)vae_dim) != 0) {
            fprintf(stderr, "vibevoice TTS: failed to load valid latent override '%s'\n", latent_file);
            return nullptr;
        }
        all_latents.swap(override_latents);
        if (verbosity >= 1) {
            fprintf(stderr, "vibevoice TTS: using latent override '%s' (%zu frames)\n", latent_file,
                    all_latents.size() / (size_t)vae_dim);
        }
    }

    int total_latent = (int)all_latents.size();
    if (verbosity >= 1) {
        float lmin = all_latents[0], lmax = all_latents[0], lsum = 0;
        for (int i = 0; i < total_latent; i++) {
            if (all_latents[i] < lmin)
                lmin = all_latents[i];
            if (all_latents[i] > lmax)
                lmax = all_latents[i];
            lsum += all_latents[i] * all_latents[i];
        }
        fprintf(stderr, "vibevoice TTS: AR generation done (latent: min=%.4f max=%.4f rms=%.4f)\n", lmin, lmax,
                sqrtf(lsum / total_latent));
    }

    // 6. Scale and decode
    const auto t_ar_done = std::chrono::high_resolution_clock::now();
    if (crispasr_env::get("CRISPASR_VIBEVOICE_BENCH") && lm_step_count > 0) {
        fprintf(stderr,
                "  BENCH LM step (%d calls): build=%.0fms (%.1f/call), alloc=%.0fms (%.1f/call), compute=%.0fms "
                "(%.1f/call)\n",
                lm_step_count, lm_build_ms, lm_build_ms / lm_step_count, lm_alloc_ms, lm_alloc_ms / lm_step_count,
                lm_compute_ms, lm_compute_ms / lm_step_count);
    }
    int actual_frames = total_latent / vae_dim;
    std::vector<float> scaled_latent(total_latent);
    for (int i = 0; i < total_latent; i++)
        scaled_latent[i] = all_latents[i] / scaling_factor - bias_factor;
    if (dump_dir) {
        vibevoice_dump_f32(dump_dir, "tts_scaled_latent", scaled_latent.data(), scaled_latent.size());
    }

    auto t_vae_build0 = std::chrono::high_resolution_clock::now();
    ggml_cgraph* dec_gf = build_vae_decoder_graph(ctx, actual_frames);
    auto t_vae_alloc0 = std::chrono::high_resolution_clock::now();
    ggml_backend_sched_reset(ctx->sched);

    // Force the entire VAE decoder graph onto CPU on backends with
    // known issues running it as a single command buffer. The decoder
    // is a 7-stage σ-VAE conv stack (6 transposed convs, 3200x upsample);
    // depending on hardware it can:
    //   - Metal: trip Apple's interactivity watchdog
    //     (kIOGPUCommandBufferCallbackErrorImpactingInteractivity) when
    //     compute exceeds ~5s, even with n_cb bumped to 4.
    //   - Vulkan on Intel iGPUs (Arc/Iris/UHD): exceed
    //     `maxComputeWorkGroupCount` for the largest transposed-conv
    //     dispatches and abort with the assertion at
    //     ggml-vulkan.cpp:6612 (issue #52, geneing).
    // Encoders / LM / diffusion stay on the active backend — only this
    // one graph runs CPU. Net cost on M1: ~10-15% of TTS time. Override
    // via VIBEVOICE_VAE_BACKEND={auto|cpu|gpu}.
    if (vibevoice_vae_should_use_cpu(ctx->backend, ctx->backend_cpu)) {
        for (int i = 0; i < ggml_graph_n_nodes(dec_gf); i++) {
            ggml_backend_sched_set_tensor_backend(ctx->sched, ggml_graph_node(dec_gf, i), ctx->backend_cpu);
        }
    }

    if (!ggml_backend_sched_alloc_graph(ctx->sched, dec_gf)) {
        fprintf(stderr, "vibevoice TTS: decoder graph alloc failed\n");
        return nullptr;
    }

    ggml_backend_tensor_set(ggml_graph_get_tensor(dec_gf, "dec_latent"), scaled_latent.data(), 0,
                            total_latent * sizeof(float));
    auto t_vae_compute0 = std::chrono::high_resolution_clock::now();

    if (core_sched_prof::compute(ctx->sched, dec_gf, "vibevoice-vae") != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "vibevoice TTS: decoder compute failed\n");
        return nullptr;
    }
    auto t_vae_compute1 = std::chrono::high_resolution_clock::now();
    if (crispasr_env::get("CRISPASR_VIBEVOICE_BENCH")) {
        fprintf(stderr, "  BENCH VAE (%d frames→%dx): build=%.0fms, alloc=%.0fms, compute=%.0fms, ops=%d\n",
                actual_frames, actual_frames * 3200,
                std::chrono::duration<double, std::milli>(t_vae_alloc0 - t_vae_build0).count(),
                std::chrono::duration<double, std::milli>(t_vae_compute0 - t_vae_alloc0).count(),
                std::chrono::duration<double, std::milli>(t_vae_compute1 - t_vae_compute0).count(),
                ggml_graph_n_nodes(dec_gf));
    }

    ggml_tensor* audio_out = ggml_graph_get_tensor(dec_gf, "dec_audio");
    int n_ch = (int)audio_out->ne[0];
    int n_audio = (int)audio_out->ne[1];
    int total_audio = n_ch * n_audio;

    const auto tts_t1 = std::chrono::high_resolution_clock::now();
    if (verbosity >= 1) {
        double tts_ms = std::chrono::duration<double, std::milli>(tts_t1 - tts_t0).count();
        double audio_sec = total_audio / 24000.0;
        fprintf(stderr, "vibevoice TTS: output %d samples (%.2f sec at 24kHz) in %.1f ms (%.2fx realtime)\n",
                total_audio, audio_sec, tts_ms, audio_sec / (tts_ms / 1000.0));
    }
    if (crispasr_env::get("CRISPASR_VIBEVOICE_BENCH")) {
        double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_done - tts_t0).count();
        double ar_ms = std::chrono::duration<double, std::milli>(t_ar_done - t_prefill_done).count();
        double vae_ms = std::chrono::duration<double, std::milli>(tts_t1 - t_ar_done).count();
        double total_ms = std::chrono::duration<double, std::milli>(tts_t1 - tts_t0).count();
        fprintf(stderr, "  BENCH phases: prefill=%.0fms (%.0f%%), AR=%.0fms (%.0f%%), VAE=%.0fms (%.0f%%)\n",
                prefill_ms, 100.0 * prefill_ms / total_ms, ar_ms, 100.0 * ar_ms / total_ms, vae_ms,
                100.0 * vae_ms / total_ms);
    }

    std::vector<float> raw_audio((size_t)total_audio);
    ggml_backend_tensor_get(audio_out, raw_audio.data(), 0, (size_t)total_audio * sizeof(float));
    if (dump_dir) {
        vibevoice_dump_f32(dump_dir, "tts_raw_audio", raw_audio.data(), raw_audio.size());
        if (crispasr_env::get("CRISPASR_VIBEVOICE_TTS_DUMP_DECODER")) {
            const char* names[] = {"dec_stem",   "dec_stage0", "dec_up1",    "dec_stage1", "dec_up2",
                                   "dec_stage2", "dec_up3",    "dec_stage3", "dec_up4",    "dec_stage4",
                                   "dec_up5",    "dec_stage5", "dec_up6",    "dec_stage6"};
            for (const char* name : names) {
                ggml_tensor* t = ggml_graph_get_tensor(dec_gf, name);
                if (!t)
                    continue;
                std::vector<float> tmp((size_t)ggml_nelements(t));
                ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * sizeof(float));
                vibevoice_dump_f32(dump_dir, name, tmp.data(), tmp.size());
            }
        }
    }

    // ── Start trim: preserve the decoder's initial samples unless there is
    //               leading digital silence. The official realtime path keeps
    //               the first decoded chunk; a fixed warmup skip can jump into
    //               a later waveform peak and create an audible click.
    const float noise_floor = 0.005f;
    int trim_start = 0;
    for (int i = 0; i < total_audio; i++) {
        if (fabsf(raw_audio[i]) > noise_floor) {
            trim_start = std::max(0, i - 800); // ~33ms attack margin
            break;
        }
    }

    // ── End trim: the EOS classifier (sigmoid > 0.5) is sensitive to
    //              accumulated F16 drift in the conditions. We sometimes
    //              fire EOS 1-2 frames after the official model would,
    //              and those extra frames contain residual speech instead
    //              of the clean trailing silence the official produces.
    //              Issue #40: that came out as the audio "ending abruptly"
    //              mid-tail. Find the last sample above a slightly
    //              stricter floor and keep ~50ms of silence margin after
    //              it; drop the rest.
    const float tail_floor = 0.01f;
    const int tail_margin_samples = 1200; // 50 ms @ 24 kHz
    int trim_end = total_audio;
    for (int i = total_audio - 1; i > trim_start; i--) {
        if (fabsf(raw_audio[i]) > tail_floor) {
            trim_end = std::min(total_audio, i + tail_margin_samples + 1);
            break;
        }
    }

    int trimmed_len = trim_end - trim_start;
    if (trimmed_len <= 0) {
        // Pathological case: no audio above floor (e.g. very short input).
        // Fall back to the full decoder output, no tail trim.
        trim_start = 0;
        trim_end = total_audio;
        trimmed_len = trim_end - trim_start;
    }

    float* out_buf = (float*)malloc((size_t)trimmed_len * sizeof(float));
    if (!out_buf)
        return nullptr;
    memcpy(out_buf, raw_audio.data() + trim_start, (size_t)trimmed_len * sizeof(float));

    // De-click the start. Some valid diffusion noise trajectories produce a
    // hot first speech latent; trimming removes the decoder warmup, but the
    // remaining audio can still begin with a non-zero impulse. A short equal-
    // power fade-in removes the hard discontinuity without audibly changing
    // normal speech attacks.
    const int fade_in_samples = 480; // 20ms @ 24 kHz
    int n_fade_in = std::min(fade_in_samples, trimmed_len);
    for (int i = 0; i < n_fade_in; i++) {
        float t = (float)i / (float)n_fade_in;
        out_buf[i] *= t * t;
    }

    // Linear fade-out over the last `fade_samples` to ensure a clean end.
    // The EOS classifier is sensitive to F16 drift in the conditions and can
    // fire 1-2 frames late vs the F32 reference, so the last decoded frame
    // sometimes still carries speech-level audio (the official model would
    // have stopped already). Fading to zero matches the perceptual quality
    // the user gets from the upstream model where the streaming decoder's
    // tail naturally lands at silence.
    const int fade_samples = 1200; // 50ms @ 24 kHz
    int n_fade = std::min(fade_samples, trimmed_len);
    for (int i = 0; i < n_fade; i++) {
        float t = (float)(n_fade - i) / (float)n_fade; // 1.0 → 0.0
        out_buf[trimmed_len - n_fade + i] *= t;
    }

    if (verbosity >= 1 && (trim_start > 0 || trim_end < total_audio))
        fprintf(stderr,
                "vibevoice TTS: trimmed %d leading + %d trailing samples (kept %d / %d), %d-sample fade-in, "
                "%d-sample fade-out\n",
                trim_start, total_audio - trim_end, trimmed_len, total_audio, n_fade_in, n_fade);

    if (out_n_samples)
        *out_n_samples = trimmed_len;
    return out_buf;
}

struct vibevoice_stream {
    vibevoice_context* ctx = nullptr; // not owned
    std::string context;
    std::vector<float> pcm;
    ggml_context* kv_ctx = nullptr;
    ggml_backend_buffer_t kv_buf = nullptr;
    ggml_tensor* kv_k = nullptr;
    ggml_tensor* kv_v = nullptr;
    int kv_max_ctx = 0;
    int kv_n_used = 0;
    uint32_t base_seed = 42;
    int chunk_index = 0;
    bool ready = false;
    bool finished = false;
};

struct vibevoice_stream_kv_scope {
    vibevoice_context* ctx;
    vibevoice_stream* stream;
    ggml_tensor* old_k;
    ggml_tensor* old_v;
    int old_max;
    int old_used;
    vibevoice_stream_kv_scope(vibevoice_stream* s)
        : ctx(s->ctx), stream(s), old_k(ctx->kv_k), old_v(ctx->kv_v), old_max(ctx->kv_max_ctx),
          old_used(ctx->kv_n_used) {
        ctx->kv_k = stream->kv_k;
        ctx->kv_v = stream->kv_v;
        ctx->kv_max_ctx = stream->kv_max_ctx;
        ctx->kv_n_used = stream->kv_n_used;
    }
    ~vibevoice_stream_kv_scope() {
        stream->kv_n_used = ctx->kv_n_used;
        ctx->kv_k = old_k;
        ctx->kv_v = old_v;
        ctx->kv_max_ctx = old_max;
        ctx->kv_n_used = old_used;
    }
};

static void vibevoice_stream_release_kv(vibevoice_stream* s) {
    if (s->kv_buf)
        ggml_backend_buffer_free(s->kv_buf);
    if (s->kv_ctx)
        ggml_free(s->kv_ctx);
    s->kv_ctx = nullptr;
    s->kv_buf = nullptr;
    s->kv_k = nullptr;
    s->kv_v = nullptr;
    s->kv_max_ctx = 0;
    s->kv_n_used = 0;
}

static bool vibevoice_stream_reserve_kv(vibevoice_stream* s, int needed) {
    if (needed > s->ctx->model.hp.stream_max_position_embeddings) {
        fprintf(stderr, "vibevoice: streaming context limit exceeded (%d > %d tokens)\n", needed,
                s->ctx->model.hp.stream_max_position_embeddings);
        return false;
    }
    if (needed <= s->kv_max_ctx)
        return true;
    const auto& hp = s->ctx->model.hp;
    int cap = std::max(1024, s->kv_max_ctx);
    while (cap < needed)
        cap *= 2;
    cap = std::min(cap, s->ctx->model.hp.stream_max_position_embeddings);

    const ggml_type type = GGML_TYPE_F16;
    const size_t one_size = (size_t)ggml_type_size(type) * hp.head_dim * cap * hp.n_kv_heads * hp.n_lm_layers;
    ggml_init_params ip = {2 * ggml_tensor_overhead(), nullptr, true};
    ggml_context* new_ctx = ggml_init(ip);
    if (!new_ctx)
        return false;
    ggml_tensor* new_k = ggml_new_tensor_4d(new_ctx, type, hp.head_dim, cap, hp.n_kv_heads, hp.n_lm_layers);
    ggml_tensor* new_v = ggml_new_tensor_4d(new_ctx, type, hp.head_dim, cap, hp.n_kv_heads, hp.n_lm_layers);
    ggml_backend_buffer_t new_buf = ggml_backend_alloc_buffer(s->ctx->backend, 2 * one_size);
    if (!new_buf) {
        ggml_free(new_ctx);
        return false;
    }
    uint8_t* base = (uint8_t*)ggml_backend_buffer_get_base(new_buf);
    ggml_backend_tensor_alloc(new_buf, new_k, base);
    ggml_backend_tensor_alloc(new_buf, new_v, base + one_size);
    ggml_backend_buffer_clear(new_buf, 0);

    // Capacity changes alter the head/layer strides. Copy each populated
    // sequence explicitly instead of treating the old cache as one flat blob.
    if (s->kv_k && s->kv_n_used > 0) {
        const size_t row_bytes = (size_t)hp.head_dim * s->kv_n_used * ggml_type_size(type);
        std::vector<uint8_t> host(row_bytes);
        for (int il = 0; il < hp.n_lm_layers; ++il) {
            for (int ih = 0; ih < hp.n_kv_heads; ++ih) {
                const size_t old_off = (size_t)il * s->kv_k->nb[3] + (size_t)ih * s->kv_k->nb[2];
                const size_t new_off = (size_t)il * new_k->nb[3] + (size_t)ih * new_k->nb[2];
                ggml_backend_tensor_get(s->kv_k, host.data(), old_off, row_bytes);
                ggml_backend_tensor_set(new_k, host.data(), new_off, row_bytes);
                ggml_backend_tensor_get(s->kv_v, host.data(), old_off, row_bytes);
                ggml_backend_tensor_set(new_v, host.data(), new_off, row_bytes);
            }
        }
    }
    if (s->kv_buf)
        ggml_backend_buffer_free(s->kv_buf);
    if (s->kv_ctx)
        ggml_free(s->kv_ctx);
    s->kv_ctx = new_ctx;
    s->kv_buf = new_buf;
    s->kv_k = new_k;
    s->kv_v = new_v;
    s->kv_max_ctx = cap;
    return true;
}

static int vibevoice_argmax(const std::vector<float>& logits) {
    if (logits.empty())
        return -1;
    return (int)std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
}

static std::string vibevoice_decode_ids(const vibevoice_model& m, const std::vector<int>& ids) {
    std::string text;
    for (int id : ids) {
        if (id < 0 || id >= (int)m.vocab.size())
            continue;
        const std::string& piece = m.vocab[id];
        if (piece.size() >= 4 && piece[0] == '<' && piece[1] == '|')
            continue;
        text += decode_qwen_piece(piece);
    }
    return text;
}

static bool vibevoice_stream_prefill(vibevoice_stream* s) {
    auto& m = s->ctx->model;
    std::string prompt =
        "You are a helpful assistant that transcribes audio input into text output. Please transcribe the following "
        "audios streamingly with these keys: speaker, content\n";
    std::string trimmed = s->context;
    while (!trimmed.empty() && std::isspace((unsigned char)trimmed.front()))
        trimmed.erase(trimmed.begin());
    while (!trimmed.empty() && std::isspace((unsigned char)trimmed.back()))
        trimmed.pop_back();
    if (!trimmed.empty()) {
        prompt.pop_back();
        prompt += " and extra info: " + trimmed + "\n";
    }
    std::vector<int32_t> ids = core_bpe::tokenize_qwen(m.token_to_id, m.merge_rank, prompt);
    if (ids.empty()) {
        fprintf(stderr, "vibevoice: streaming prompt tokenization failed\n");
        return false;
    }
    std::vector<float> embeds = run_token_embedding_lookup(s->ctx, ids.data(), (int)ids.size());
    const char* dump_dir = crispasr_env::get("CRISPASR_VIBEVOICE_DUMP_DIR");
    vibevoice_dump_i32(dump_dir, "prompt_ids", ids.data(), ids.size());
    if (embeds.size() != (size_t)ids.size() * m.hp.d_lm || !vibevoice_stream_reserve_kv(s, (int)ids.size() + 512))
        return false;
    vibevoice_stream_kv_scope scope(s);
    ggml_backend_buffer_clear(s->kv_buf, 0);
    std::vector<float> logits;
    if (!vibevoice_run_asr_decoder(s->ctx, embeds.data(), (int)ids.size(), 0, logits))
        return false;
    vibevoice_dump_f32(dump_dir, "prefill_logits", logits.data(), logits.size());
    s->ctx->kv_n_used = (int)ids.size();
    return true;
}

static bool vibevoice_stream_process_window(vibevoice_stream* s, const float* window,
                                            vibevoice_stream_callback callback, void* user_data) {
    auto& hp = s->ctx->model.hp;
    const int window_samples = (hp.stream_chunk_frames + hp.stream_lookahead_frames) * hp.stream_frame_samples;
    int n_frames = 0, d_lm = 0;
    // Each official encode_speech call consumes fresh posterior noise. The
    // native sampler is independently seeded, so advance it per chunk instead
    // of accidentally replaying identical noise for every equal-size window.
    const uint32_t saved_seed = s->ctx->params.seed;
    s->ctx->params.seed = s->base_seed + (uint32_t)s->chunk_index;
    float* raw_features = vibevoice_encode_speech(s->ctx, window, window_samples, &n_frames, &d_lm);
    s->ctx->params.seed = saved_seed;
    if (!raw_features || d_lm != hp.d_lm) {
        free(raw_features);
        return false;
    }
    std::vector<float> features(raw_features, raw_features + (size_t)n_frames * d_lm);
    free(raw_features);
    const char* dump_dir = crispasr_env::get("CRISPASR_VIBEVOICE_DUMP_DIR");
    char dump_name[96];
    snprintf(dump_name, sizeof(dump_name), "chunk_%03d_speech_features", s->chunk_index);
    vibevoice_dump_f32(dump_dir, dump_name, features.data(), features.size());

    const int32_t marker_ids[2] = {hp.stream_speech_start_id, hp.stream_speech_end_id};
    const auto marker_embeds = run_token_embedding_lookup(s->ctx, marker_ids, 2);
    if (marker_embeds.size() != (size_t)2 * d_lm)
        return false;
    const int n_input = n_frames + 2;
    std::vector<float> embeds((size_t)n_input * d_lm);
    memcpy(embeds.data(), marker_embeds.data(), (size_t)d_lm * sizeof(float));
    memcpy(embeds.data() + d_lm, features.data(), features.size() * sizeof(float));
    memcpy(embeds.data() + (size_t)(n_frames + 1) * d_lm, marker_embeds.data() + d_lm, (size_t)d_lm * sizeof(float));

    if (!vibevoice_stream_reserve_kv(s, s->kv_n_used + n_input + 257))
        return false;
    vibevoice_stream_kv_scope scope(s);
    std::vector<float> logits;
    if (!vibevoice_run_asr_decoder(s->ctx, embeds.data(), n_input, s->ctx->kv_n_used, logits))
        return false;
    snprintf(dump_name, sizeof(dump_name), "chunk_%03d_audio_logits", s->chunk_index);
    vibevoice_dump_f32(dump_dir, dump_name, logits.data(), logits.size());
    s->ctx->kv_n_used += n_input;

    std::vector<int> output;
    int token = vibevoice_argmax(logits);
    const int eos = core_vibevoice_asr_prompt::EOS;
    for (int step = 0; step < 256 && token != hp.stream_text_chunk_end_id && token != eos; ++step) {
        if (token < 0)
            return false;
        output.push_back(token);
        const int32_t id = token;
        const auto token_embed = run_token_embedding_lookup(s->ctx, &id, 1);
        if (token_embed.size() != (size_t)d_lm ||
            !vibevoice_run_asr_decoder(s->ctx, token_embed.data(), 1, s->ctx->kv_n_used, logits))
            return false;
        ++s->ctx->kv_n_used;
        if (step < 4) {
            snprintf(dump_name, sizeof(dump_name), "chunk_%03d_step_%03d_logits", s->chunk_index, step);
            vibevoice_dump_f32(dump_dir, dump_name, logits.data(), logits.size());
        }
        token = vibevoice_argmax(logits);
    }

    // Upstream always advances the persistent state with one chunk delimiter,
    // including when generation hit EOS or its safety cap.
    const int32_t delimiter = hp.stream_text_chunk_end_id;
    const auto delimiter_embed = run_token_embedding_lookup(s->ctx, &delimiter, 1);
    if (delimiter_embed.size() != (size_t)d_lm ||
        !vibevoice_run_asr_decoder(s->ctx, delimiter_embed.data(), 1, s->ctx->kv_n_used, logits))
        return false;
    ++s->ctx->kv_n_used;

    // Match the official reference's persistent-state probe: layer 0, final
    // sequence position, every KV head. This catches a stream that happens to
    // decode one chunk correctly but loses or rebuilds its cache afterward.
    if (dump_dir && dump_dir[0]) {
        std::vector<float> kv_tail((size_t)hp.n_kv_heads * hp.head_dim);
        std::vector<ggml_fp16_t> kv_tail_f16((size_t)hp.head_dim);
        for (int ih = 0; ih < hp.n_kv_heads; ++ih) {
            const size_t offset =
                (size_t)ih * s->ctx->kv_k->nb[2] + (size_t)(s->ctx->kv_n_used - 1) * s->ctx->kv_k->nb[1];
            ggml_backend_tensor_get(s->ctx->kv_k, kv_tail_f16.data(), offset,
                                    (size_t)hp.head_dim * sizeof(ggml_fp16_t));
            for (int id = 0; id < hp.head_dim; ++id)
                kv_tail[(size_t)ih * hp.head_dim + id] = ggml_fp16_to_fp32(kv_tail_f16[(size_t)id]);
        }
        snprintf(dump_name, sizeof(dump_name), "chunk_%03d_kv_key0_tail", s->chunk_index);
        vibevoice_dump_f32(dump_dir, dump_name, kv_tail.data(), kv_tail.size());
    }

    if (!output.empty()) {
        std::vector<int32_t> dumped(output.begin(), output.end());
        snprintf(dump_name, sizeof(dump_name), "chunk_%03d_generated_ids", s->chunk_index);
        vibevoice_dump_i32(dump_dir, dump_name, dumped.data(), dumped.size());
    }

    const std::string chunk = vibevoice_decode_ids(s->ctx->model, output);
    ++s->chunk_index;
    if (callback)
        callback(chunk.c_str(), user_data);
    return true;
}

extern "C" bool vibevoice_is_asr_streaming(const vibevoice_context* ctx) {
    return ctx && ctx->model.hp.asr_streaming;
}

extern "C" int vibevoice_stream_chunk_samples(const vibevoice_context* ctx) {
    return ctx ? ctx->model.hp.stream_chunk_frames * ctx->model.hp.stream_frame_samples : 0;
}

extern "C" int vibevoice_stream_lookahead_samples(const vibevoice_context* ctx) {
    return ctx ? ctx->model.hp.stream_lookahead_frames * ctx->model.hp.stream_frame_samples : 0;
}

extern "C" vibevoice_stream* vibevoice_stream_open(vibevoice_context* ctx, const char* context) {
    if (!vibevoice_has_asr(ctx) || !ctx->model.hp.asr_streaming || ctx->model.merge_rank.empty())
        return nullptr;
    auto* s = new vibevoice_stream();
    s->ctx = ctx;
    s->base_seed = ctx->params.seed ? ctx->params.seed : 42u;
    if (context)
        s->context = context;
    std::lock_guard<std::mutex> lock(ctx->compute_mutex);
    s->ready = vibevoice_stream_prefill(s);
    if (!s->ready) {
        vibevoice_stream_release_kv(s);
        delete s;
        return nullptr;
    }
    return s;
}

extern "C" int vibevoice_stream_feed(vibevoice_stream* s, const float* samples, int n_samples, bool flush,
                                     vibevoice_stream_callback callback, void* user_data) {
    if (!s || !s->ready || s->finished || n_samples < 0 || (n_samples > 0 && !samples))
        return -1;
    if (n_samples > 0)
        s->pcm.insert(s->pcm.end(), samples, samples + n_samples);
    const int chunk = vibevoice_stream_chunk_samples(s->ctx);
    const int lookahead = vibevoice_stream_lookahead_samples(s->ctx);
    const int window = chunk + lookahead;
    int emitted = 0;
    std::lock_guard<std::mutex> lock(s->ctx->compute_mutex);
    while ((int)s->pcm.size() >= window) {
        if (!vibevoice_stream_process_window(s, s->pcm.data(), callback, user_data))
            return -2;
        s->pcm.erase(s->pcm.begin(), s->pcm.begin() + chunk);
        ++emitted;
    }
    // Once at least one window has run, the remaining `lookahead` samples were
    // already encoded as that window's right context. A later empty flush must
    // not decode those samples a second time.
    if (flush && ((s->chunk_index == 0 && !s->pcm.empty()) || (int)s->pcm.size() > lookahead)) {
        std::vector<float> padded((size_t)window, 0.0f);
        memcpy(padded.data(), s->pcm.data(), s->pcm.size() * sizeof(float));
        if (!vibevoice_stream_process_window(s, padded.data(), callback, user_data))
            return -2;
        ++emitted;
    }
    if (flush) {
        s->pcm.clear();
        s->finished = true;
    }
    return emitted;
}

extern "C" void vibevoice_stream_reset(vibevoice_stream* s) {
    if (!s)
        return;
    std::lock_guard<std::mutex> lock(s->ctx->compute_mutex);
    s->pcm.clear();
    s->finished = false;
    s->chunk_index = 0;
    s->ready = vibevoice_stream_prefill(s);
}

extern "C" void vibevoice_stream_free(vibevoice_stream* s) {
    if (!s)
        return;
    vibevoice_stream_release_kv(s);
    delete s;
}

static char* vibevoice_transcribe_streaming_model(vibevoice_context* ctx, const float* samples, int n_samples,
                                                  const char* context) {
    vibevoice_stream* stream = vibevoice_stream_open(ctx, context);
    if (!stream)
        return nullptr;
    std::string text;
    auto append = [](const char* chunk, void* user) {
        if (chunk)
            *static_cast<std::string*>(user) += chunk;
    };
    const int rc = vibevoice_stream_feed(stream, samples, n_samples, true, append, &text);
    vibevoice_stream_free(stream);
    if (rc < 0 || text.empty())
        return nullptr;
    char* out = (char*)malloc(text.size() + 1);
    memcpy(out, text.c_str(), text.size() + 1);
    return out;
}

extern "C" char* vibevoice_transcribe(struct vibevoice_context* ctx, const float* samples, int n_samples) {
    if (vibevoice_is_asr_streaming(ctx))
        return vibevoice_transcribe_streaming_model(ctx, samples, n_samples, nullptr);
    if (!ctx)
        return nullptr;
    std::lock_guard<std::mutex> lock(ctx->compute_mutex);
    return vibevoice_transcribe_impl(ctx, samples, n_samples, nullptr, nullptr, nullptr);
}

extern "C" char* vibevoice_transcribe_with_context(struct vibevoice_context* ctx, const float* samples, int n_samples,
                                                   const char* context) {
    if (vibevoice_is_asr_streaming(ctx))
        return vibevoice_transcribe_streaming_model(ctx, samples, n_samples, context);
    if (!ctx)
        return nullptr;
    std::lock_guard<std::mutex> lock(ctx->compute_mutex);
    return vibevoice_transcribe_impl(ctx, samples, n_samples, nullptr, nullptr, context);
}

static struct vibevoice_result* vibevoice_transcribe_with_probs_impl(struct vibevoice_context* ctx,
                                                                     const float* samples, int n_samples,
                                                                     const char* context) {
    if (vibevoice_is_asr_streaming(ctx)) {
        char* text = vibevoice_transcribe_streaming_model(ctx, samples, n_samples, context);
        if (!text)
            return nullptr;
        auto* r = (vibevoice_result*)calloc(1, sizeof(vibevoice_result));
        r->text = text;
        return r;
    }
    if (!ctx)
        return nullptr;
    std::lock_guard<std::mutex> lock(ctx->compute_mutex);
    std::vector<int32_t> ids;
    std::vector<float> probs;
    char* text = vibevoice_transcribe_impl(ctx, samples, n_samples, &ids, &probs, context);
    if (!text)
        return nullptr;
    auto* r = (vibevoice_result*)calloc(1, sizeof(vibevoice_result));
    r->text = text;
    r->n_tokens = (int)ids.size();
    if (r->n_tokens > 0) {
        r->token_ids = (int*)malloc(sizeof(int) * (size_t)r->n_tokens);
        r->token_probs = (float*)malloc(sizeof(float) * (size_t)r->n_tokens);
        for (int i = 0; i < r->n_tokens; i++) {
            r->token_ids[i] = ids[i];
            r->token_probs[i] = probs[i];
        }
    }
    return r;
}

extern "C" struct vibevoice_result* vibevoice_transcribe_with_probs(struct vibevoice_context* ctx, const float* samples,
                                                                    int n_samples) {
    return vibevoice_transcribe_with_probs_impl(ctx, samples, n_samples, nullptr);
}

extern "C" struct vibevoice_result* vibevoice_transcribe_with_probs_and_context(struct vibevoice_context* ctx,
                                                                                const float* samples, int n_samples,
                                                                                const char* context) {
    return vibevoice_transcribe_with_probs_impl(ctx, samples, n_samples, context);
}

extern "C" void vibevoice_result_free(struct vibevoice_result* r) {
    if (!r)
        return;
    free(r->text);
    free(r->token_ids);
    free(r->token_probs);
    free(r);
}

extern "C" bool vibevoice_is_realtime_tts(const struct vibevoice_context* ctx) {
    if (!ctx || ctx->model.hp.tts_n_layers == 0 || vibevoice_has_asr(ctx))
        return false;
    return ctx->model.tensors.count("tts_lm.tok_emb.weight") != 0;
}

extern "C" bool vibevoice_has_asr(const struct vibevoice_context* ctx) {
    if (!ctx || !ctx->model.hp.asr_checkpoint)
        return false;
    bool has_at = false, has_st = false;
    for (const auto& kv : ctx->model.tensors) {
        // The official ASR checkpoints remove the diffusion prediction head.
        // Base TTS checkpoints retain it alongside both tokenizer encoders,
        // including legacy GGUFs mislabeled vibevoice-asr by our converter.
        if (kv.first.rfind("pred.", 0) == 0)
            return false;
        if (kv.first.rfind("at_enc.", 0) == 0)
            has_at = true;
        if (kv.first.rfind("st_enc.", 0) == 0)
            has_st = true;
    }
    return has_at && has_st;
}

extern "C" const char* vibevoice_token_text(struct vibevoice_context* ctx, int id) {
    if (!ctx || id < 0 || id >= (int)ctx->model.vocab.size())
        return "";
    return ctx->model.vocab[id].c_str();
}
