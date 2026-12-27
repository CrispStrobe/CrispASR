// pocket_tts.cpp -- Kyutai Pocket TTS (100M, continuous-latent AR) runtime.
//
// Architecture overview (see pocket_tts.h for full description):
//   1. Tokenize text with SentencePiece -> embed via learned LUT (4001 x 1024)
//   2. Optionally prepend voice conditioning (Mimi VAE encode + project)
//   3. AR loop at 12.5 Hz:
//      a. Feed current latent (32-dim, NaN for BOS) through input_linear (32->1024)
//      b. Concatenate text embeddings + audio input, run through 6-layer
//         causal transformer (1024D, 16H, RoPE, pre-norm LN, GELU FFN)
//      c. Take last position output, check EOS via out_eos linear
//      d. Consistency head (SimpleMLPAdaLN):
//         - Sample noise from N(0, temp^0.5), optionally clamped
//         - LSD decode: iteratively apply flow_net(backbone_out, s, t, x)
//           where s,t are timestep scalars, x is current noise/latent
//         - flow_net = input_proj + ResBlocks(AdaLN) + FinalLayer(AdaLN)
//         - Each ResBlock: LN(x)*scale+shift -> MLP -> gate
//         - Conditioning: sum of two TimestepEmbedders + cond_embed(backbone_out)
//      e. Output: 32-dim continuous float vector (the next latent)
//   4. Denormalize latents: x * emb_std + emb_mean
//   5. Mimi VAE decoder:
//      a. DummyQuantizer Conv1d projection (32 -> 512)
//      b. Upsample (stride-16 transposed conv, 32->512)
//      c. Decoder transformer (2L, 512D, 8H, LayerScale, context=250)
//      d. SEANet decoder (512 -> 1ch, ratios [6,5,4], hop=120)
//   6. Output: 24 kHz mono PCM

#include "pocket_tts.h"

#include "core/attention.h" // core_attn::view_kv_enabled
#include "core/conv.h"
#include "core/cpu_conv1d_op.h"
#include "core/cpu_elu.h"
#include "core/cpu_ops.h" // core_cpu::to_f32 (quantized-safe weight read)
#include "core/gguf_loader.h"
#include "core/sentencepiece.h"
#include "core/gpu_backend_pref.h" // crispasr_init_gpu_backend (#214)
#include "core/crispasr_env.h"
#include "../examples/json.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
#include "core/ggml_cpu_backend.h"

// ── SentencePiece tokenizer ───────────────────────────────────────
// The GGUF stores tokenizer.ggml.tokens + tokenizer.ggml.scores arrays
// (unigram vocab extracted by the converter from the .model protobuf).
// At init we load these into token_to_id / scores and use the shared
// core_spm::tokenize Viterbi segmenter.

namespace {

// ===========================================================================
// Bench instrumentation — `POCKET_TTS_BENCH=1` for per-stage timings.
// ===========================================================================

static bool pocket_tts_bench_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = crispasr_env::get("CRISPASR_POCKET_TTS_BENCH");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

struct pocket_tts_bench_stage {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit pocket_tts_bench_stage(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~pocket_tts_bench_stage() {
        if (!pocket_tts_bench_enabled())
            return;
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::fprintf(stderr, "  pocket_tts_bench: %-22s %.2f ms\n", name, ms);
    }
};

// ── Hyperparameters ────────────────────────────────────────────────

struct pocket_tts_flow_lm_hp {
    uint32_t d_model = 1024;
    uint32_t num_heads = 16;
    uint32_t num_layers = 6;
    uint32_t hidden_scale = 4; // ff_dim = d_model * hidden_scale
    uint32_t max_period = 10000;
    uint32_t latent_dim = 32;
    uint32_t n_bins = 4000; // vocab size
    uint32_t lut_dim = 1024;
    uint32_t insert_bos_before_voice = 1;
    // Optional model-level defaults (e.g. Gradium Phonon-31M sets eos_threshold=4.0, lsd_decode_steps=1).
    float eos_threshold = -1e9f;
    uint32_t lsd_decode_steps = 0;
    uint32_t time_rms_norm_uncentered = 0; // 0 = centred var/(n-1) (Pocket-TTS), 1 = uncentred mean(x^2) (Phonon)

    uint32_t head_dim() const { return d_model / num_heads; }
    uint32_t ff_dim() const { return d_model * hidden_scale; }
};

struct pocket_tts_flow_head_hp {
    uint32_t flow_dim = 512;
    uint32_t flow_depth = 6;
    uint32_t num_time_conds = 2;
    uint32_t freq_embed_size = 256;
};

struct pocket_tts_mimi_hp {
    uint32_t sample_rate = 24000;
    uint32_t frame_rate_num = 25;
    uint32_t frame_rate_den = 2;
    uint32_t inner_dim = 32;
    uint32_t outer_dim = 512;
    uint32_t channels = 1;

    // SEANet
    uint32_t seanet_dimension = 512;
    uint32_t seanet_n_filters = 64;
    uint32_t seanet_n_residual_layers = 1;
    uint32_t seanet_kernel_size = 7;
    uint32_t seanet_residual_kernel_size = 3;
    uint32_t seanet_last_kernel_size = 3;
    uint32_t seanet_dilation_base = 2;
    uint32_t seanet_compress = 2;
    std::vector<int> seanet_ratios = {6, 5, 4};

    // Transformer
    uint32_t xfmr_d_model = 512;
    uint32_t xfmr_num_heads = 8;
    uint32_t xfmr_num_layers = 2;
    uint32_t xfmr_dim_feedforward = 2048;
    uint32_t xfmr_context = 250;
    float xfmr_layer_scale_init = 0.01f;

    // Quantizer
    uint32_t quant_in_dim = 32;
    uint32_t quant_out_dim = 512;

    float frame_rate() const { return (float)frame_rate_num / frame_rate_den; }
    uint32_t hop_length() const {
        uint32_t h = 1;
        for (int r : seanet_ratios)
            h *= r;
        return h;
    }
    float encoder_frame_rate() const { return (float)sample_rate / hop_length(); }
    uint32_t downsample_stride() const { return (uint32_t)(encoder_frame_rate() / frame_rate()); }
};

// ── Transformer layer weights ──────────────────────────────────────

struct pocket_tts_transformer_layer {
    ggml_tensor* attn_norm_w = nullptr;   // LayerNorm weight
    ggml_tensor* attn_norm_b = nullptr;   // LayerNorm bias
    ggml_tensor* attn_in_proj = nullptr;  // (3*d_model, d_model) fused QKV
    ggml_tensor* attn_out_proj = nullptr; // (d_model, d_model)
    ggml_tensor* ffn_norm_w = nullptr;    // LayerNorm weight
    ggml_tensor* ffn_norm_b = nullptr;    // LayerNorm bias
    ggml_tensor* ffn_linear1 = nullptr;   // (ff_dim, d_model)
    ggml_tensor* ffn_linear2 = nullptr;   // (d_model, ff_dim)

    // Mimi transformer layers also have LayerScale
    ggml_tensor* layer_scale_1 = nullptr; // (d_model,) or null
    ggml_tensor* layer_scale_2 = nullptr; // (d_model,) or null
};

// ── Flow network (consistency head) weights ────────────────────────

struct pocket_tts_flow_resblock {
    ggml_tensor* ln_w = nullptr;          // LayerNorm weight
    ggml_tensor* ln_b = nullptr;          // LayerNorm bias
    ggml_tensor* mlp_linear1 = nullptr;   // (flow_dim, flow_dim)
    ggml_tensor* mlp_linear1_b = nullptr; // (flow_dim,)
    ggml_tensor* mlp_linear2 = nullptr;   // (flow_dim, flow_dim)
    ggml_tensor* mlp_linear2_b = nullptr; // (flow_dim,)
    ggml_tensor* ada_linear = nullptr;    // (3*flow_dim, flow_dim)
    ggml_tensor* ada_bias = nullptr;      // (3*flow_dim,)
};

struct pocket_tts_flow_net {
    ggml_tensor* input_proj = nullptr; // (flow_dim, latent_dim)
    ggml_tensor* input_proj_b = nullptr;
    ggml_tensor* cond_embed = nullptr; // (flow_dim, d_model)
    ggml_tensor* cond_embed_b = nullptr;

    // TimestepEmbedders (num_time_conds=2)
    // Each: linear1(freq_embed_size->flow_dim) + SiLU + linear2(flow_dim->flow_dim) + RMSNorm
    struct timestep_embedder {
        ggml_tensor* linear1_w = nullptr; // (flow_dim, freq_embed_size)
        ggml_tensor* linear1_b = nullptr;
        ggml_tensor* linear2_w = nullptr; // (flow_dim, flow_dim)
        ggml_tensor* linear2_b = nullptr;
        ggml_tensor* rms_alpha = nullptr; // (flow_dim,)
        ggml_tensor* freqs = nullptr;     // (freq_embed_size/2,)
    };
    std::vector<timestep_embedder> time_embeds;

    std::vector<pocket_tts_flow_resblock> res_blocks;

    // FinalLayer
    // norm_final is elementwise_affine=False, so no params
    ggml_tensor* final_linear = nullptr; // (latent_dim, flow_dim)
    ggml_tensor* final_linear_b = nullptr;
    ggml_tensor* final_ada = nullptr; // (2*flow_dim, flow_dim)
    ggml_tensor* final_ada_b = nullptr;
};

// ── SEANet decoder weights ─────────────────────────────────────────

struct seanet_resblock_weights {
    // Two conv layers per block: conv0 (dim/compress input, dim/compress out)
    //                           conv1 (dim/compress input, dim out)
    ggml_tensor* conv0_w = nullptr; // (out_ch, in_ch, kernel)
    ggml_tensor* conv0_b = nullptr;
    ggml_tensor* conv1_w = nullptr;
    ggml_tensor* conv1_b = nullptr;
};

struct seanet_decoder_stage {
    // Transposed conv for upsampling
    ggml_tensor* convtr_w = nullptr;
    ggml_tensor* convtr_b = nullptr;
    ggml_tensor* convtr_w_perm = nullptr; // pre-permuted for decomposed col2im path
    // Residual blocks
    std::vector<seanet_resblock_weights> resblocks;
};

struct seanet_decoder_weights {
    ggml_tensor* initial_conv_w = nullptr; // (mult*n_filters, dimension, kernel)
    ggml_tensor* initial_conv_b = nullptr;
    std::vector<seanet_decoder_stage> stages;
    ggml_tensor* final_conv_w = nullptr; // (channels, n_filters, kernel)
    ggml_tensor* final_conv_b = nullptr;
};

// ── SEANet encoder weights (for voice cloning) ─────────────────────

struct seanet_encoder_stage {
    std::vector<seanet_resblock_weights> resblocks;
    ggml_tensor* conv_w = nullptr; // downsampling conv
    ggml_tensor* conv_b = nullptr;
};

struct seanet_encoder_weights {
    ggml_tensor* initial_conv_w = nullptr;
    ggml_tensor* initial_conv_b = nullptr;
    std::vector<seanet_encoder_stage> stages;
    ggml_tensor* final_conv_w = nullptr;
    ggml_tensor* final_conv_b = nullptr;
};

// ── Full model ─────────────────────────────────────────────────────

struct pocket_tts_model {
    pocket_tts_flow_lm_hp flow_lm_hp;
    pocket_tts_flow_head_hp flow_head_hp;
    pocket_tts_mimi_hp mimi_hp;

    bool has_voice_cloning = false;

    // FlowLM
    ggml_tensor* conditioner_embed = nullptr; // (n_bins+1, lut_dim)
    ggml_tensor* input_linear = nullptr;      // (d_model, latent_dim)
    ggml_tensor* out_norm_w = nullptr;        // (d_model,)
    ggml_tensor* out_norm_b = nullptr;        // (d_model,)
    ggml_tensor* out_eos_w = nullptr;         // (1, d_model)
    ggml_tensor* out_eos_b = nullptr;         // (1,)
    ggml_tensor* bos_emb = nullptr;           // (latent_dim,)
    ggml_tensor* bos_before_voice = nullptr;  // (1, 1, d_model)
    ggml_tensor* emb_std = nullptr;           // (latent_dim,)
    ggml_tensor* emb_mean = nullptr;          // (latent_dim,)

    // Speaker projection (voice cloning)
    ggml_tensor* speaker_proj = nullptr; // (d_model, inner_dim)
    // Optional Gradium Phonon additive conditioner sum bias (d_model,) and embedded default voice (d_model, n_frames).
    ggml_tensor* cond_sum_bias = nullptr;
    ggml_tensor* default_voice = nullptr;

    std::vector<pocket_tts_transformer_layer> backbone_layers;
    pocket_tts_flow_net flow_net;

    // Mimi decoder
    ggml_tensor* quant_proj_w = nullptr;    // (outer_dim, inner_dim, 1)
    ggml_tensor* upsample_conv_w = nullptr; // transposed conv for 32->512 upsample
    ggml_tensor* upsample_conv_b = nullptr;
    std::vector<pocket_tts_transformer_layer> dec_transformer_layers;
    ggml_tensor* dec_xfmr_input_proj = nullptr;  // if d_model != input_dim
    ggml_tensor* dec_xfmr_output_proj = nullptr; // if d_model != output_dim
    seanet_decoder_weights seanet_dec;

    // Mimi encoder (only if has_voice_cloning)
    ggml_tensor* downsample_conv_w = nullptr;
    ggml_tensor* downsample_conv_b = nullptr;
    std::vector<pocket_tts_transformer_layer> enc_transformer_layers;
    ggml_tensor* enc_xfmr_input_proj = nullptr;
    ggml_tensor* enc_xfmr_output_proj = nullptr;
    seanet_encoder_weights seanet_enc;

    // SentencePiece tokenizer (loaded from tokenizer.ggml.tokens/scores)
    std::unordered_map<std::string, int32_t> token_to_id;
    std::vector<std::string> id_to_token;
    std::vector<float> spm_scores;
    int32_t unk_id = 0;
};

// ── KV cache for transformer ───────────────────────────────────────

struct pocket_tts_kv_cache {
    std::vector<float> k; // (n_layers, max_seq, n_heads, head_dim)
    std::vector<float> v;
    int max_seq = 0;
    int n_layers = 0;
    int n_heads = 0;
    int head_dim = 0;
    int offset = 0; // current write position

    // The same cache on the backend, (head_dim, max_seq, n_heads, n_layers), read in place by the ggml step.
    ggml_context* live_ctx = nullptr;
    ggml_backend_buffer_t live_buf = nullptr;
    ggml_tensor* live_k = nullptr;
    ggml_tensor* live_v = nullptr;
    int n_live = 0; // positions it holds
};

// One evaluation of the flow network as a graph on the CPU backend, built once and run for every frame.
struct pocket_tts_flow_graph {
    ggml_context* ctx_w = nullptr; // F32 copies of the weights that are not F32 in the file
    ggml_backend_buffer_t buf_w = nullptr;
    ggml_context* ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_tensor* x = nullptr;     // (latent_dim)
    ggml_tensor* cond = nullptr;  // (d_model)
    ggml_tensor* t_emb = nullptr; // (flow_dim) mean of the two timestep embeddings
    ggml_tensor* out = nullptr;   // (latent_dim)
    bool failed = false;

    struct timestep {
        float s, t;
        std::vector<float> emb;
    };
    std::vector<timestep> timesteps; // the embeddings depend on (s, t) alone
};

} // namespace

// ── Context ────────────────────────────────────────────────────────

struct pocket_tts_context {
    pocket_tts_context_params params;
    pocket_tts_model model;

    // GGML backends + scheduler (§140 GPU/sched migration)
    ggml_backend_t backend = nullptr; // GPU or CPU (chosen at init)
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_context* ctx_w = nullptr;         // weight tensor metadata
    ggml_backend_buffer_t buf_w = nullptr; // weight data buffer
    ggml_context* ctx_perm = nullptr;      // permuted ConvTranspose1d weights
    ggml_backend_buffer_t buf_perm = nullptr;
    core_cpu_conv1d::PackedConvs enc_convs; // the Mimi encoder always runs on the CPU
    core_cpu_conv1d::PackedConvs dec_convs;

    // KV caches
    pocket_tts_kv_cache backbone_kv;
    pocket_tts_kv_cache dec_xfmr_kv; // Mimi decoder transformer

    pocket_tts_flow_graph flow_graph;

    // Voice conditioning state
    bool has_voice_state = false;
    std::vector<float> voice_conditioning; // (n_voice_frames, d_model)
    int n_voice_frames = 0;
    // Official Kyutai embeddings_v3 files contain the already-prefilled
    // FlowLM transformer K/V state, not audio.  Stored compactly as
    // [layer][frame][head][head_dim] and expanded into backbone_kv per run.
    bool has_prepared_voice_state = false;
    std::vector<float> prepared_voice_k;
    std::vector<float> prepared_voice_v;

    // RNG
    std::mt19937 rng;

    int verbosity = 1;
};

namespace { // reopen anonymous namespace for internal helpers

static ggml_backend_t pocket_cpu_backend(pocket_tts_context* pctx) {
    return pctx->backend_cpu;
}

// ── Helpers ────────────────────────────────────────────────────────

static uint32_t gguf_get_u32(struct gguf_context* meta, const char* key, uint32_t def) {
    int idx = gguf_find_key(meta, key);
    if (idx < 0)
        return def;
    return (uint32_t)gguf_get_val_u32(meta, idx);
}

static float gguf_get_f32(struct gguf_context* meta, const char* key, float def) {
    int idx = gguf_find_key(meta, key);
    if (idx < 0)
        return def;
    return gguf_get_val_f32(meta, idx);
}

static std::string gguf_get_str(struct gguf_context* meta, const char* key, const char* def) {
    int idx = gguf_find_key(meta, key);
    if (idx < 0)
        return def;
    return gguf_get_val_str(meta, idx);
}

// ── Load model from GGUF ───────────────────────────────────────────

static bool load_hparams(struct gguf_context* meta, pocket_tts_model& m) {
    auto& h = m.flow_lm_hp;
    h.d_model = gguf_get_u32(meta, "pocket_tts.flow_lm.d_model", h.d_model);
    h.num_heads = gguf_get_u32(meta, "pocket_tts.flow_lm.num_heads", h.num_heads);
    h.num_layers = gguf_get_u32(meta, "pocket_tts.flow_lm.num_layers", h.num_layers);
    h.hidden_scale = gguf_get_u32(meta, "pocket_tts.flow_lm.hidden_scale", h.hidden_scale);
    h.max_period = gguf_get_u32(meta, "pocket_tts.flow_lm.max_period", h.max_period);
    h.latent_dim = gguf_get_u32(meta, "pocket_tts.flow_lm.latent_dim", h.latent_dim);
    h.n_bins = gguf_get_u32(meta, "pocket_tts.flow_lm.n_bins", h.n_bins);
    h.lut_dim = gguf_get_u32(meta, "pocket_tts.flow_lm.lut_dim", h.lut_dim);
    h.insert_bos_before_voice =
        gguf_get_u32(meta, "pocket_tts.flow_lm.insert_bos_before_voice", h.insert_bos_before_voice);
    h.eos_threshold = gguf_get_f32(meta, "pocket_tts.flow_lm.eos_threshold", h.eos_threshold);
    h.lsd_decode_steps = gguf_get_u32(meta, "pocket_tts.flow_lm.lsd_decode_steps", h.lsd_decode_steps);
    h.time_rms_norm_uncentered =
        gguf_get_u32(meta, "pocket_tts.flow_lm.time_rms_norm_uncentered", h.time_rms_norm_uncentered);

    auto& fh = m.flow_head_hp;
    fh.flow_dim = gguf_get_u32(meta, "pocket_tts.flow_head.flow_dim", fh.flow_dim);
    fh.flow_depth = gguf_get_u32(meta, "pocket_tts.flow_head.flow_depth", fh.flow_depth);
    fh.num_time_conds = gguf_get_u32(meta, "pocket_tts.flow_head.num_time_conds", fh.num_time_conds);
    fh.freq_embed_size = gguf_get_u32(meta, "pocket_tts.flow_head.freq_embed_size", fh.freq_embed_size);

    auto& mi = m.mimi_hp;
    mi.sample_rate = gguf_get_u32(meta, "pocket_tts.mimi.sample_rate", mi.sample_rate);
    mi.frame_rate_num = gguf_get_u32(meta, "pocket_tts.mimi.frame_rate_num", mi.frame_rate_num);
    mi.frame_rate_den = gguf_get_u32(meta, "pocket_tts.mimi.frame_rate_den", mi.frame_rate_den);
    mi.inner_dim = gguf_get_u32(meta, "pocket_tts.mimi.inner_dim", mi.inner_dim);
    mi.outer_dim = gguf_get_u32(meta, "pocket_tts.mimi.outer_dim", mi.outer_dim);
    mi.channels = gguf_get_u32(meta, "pocket_tts.mimi.channels", mi.channels);

    mi.seanet_dimension = gguf_get_u32(meta, "pocket_tts.mimi.seanet_dimension", mi.seanet_dimension);
    mi.seanet_n_filters = gguf_get_u32(meta, "pocket_tts.mimi.seanet_n_filters", mi.seanet_n_filters);
    mi.seanet_n_residual_layers =
        gguf_get_u32(meta, "pocket_tts.mimi.seanet_n_residual_layers", mi.seanet_n_residual_layers);
    mi.seanet_kernel_size = gguf_get_u32(meta, "pocket_tts.mimi.seanet_kernel_size", mi.seanet_kernel_size);
    mi.seanet_residual_kernel_size =
        gguf_get_u32(meta, "pocket_tts.mimi.seanet_residual_kernel_size", mi.seanet_residual_kernel_size);
    mi.seanet_last_kernel_size =
        gguf_get_u32(meta, "pocket_tts.mimi.seanet_last_kernel_size", mi.seanet_last_kernel_size);
    mi.seanet_dilation_base = gguf_get_u32(meta, "pocket_tts.mimi.seanet_dilation_base", mi.seanet_dilation_base);
    mi.seanet_compress = gguf_get_u32(meta, "pocket_tts.mimi.seanet_compress", mi.seanet_compress);

    mi.xfmr_d_model = gguf_get_u32(meta, "pocket_tts.mimi.xfmr_d_model", mi.xfmr_d_model);
    mi.xfmr_num_heads = gguf_get_u32(meta, "pocket_tts.mimi.xfmr_num_heads", mi.xfmr_num_heads);
    mi.xfmr_num_layers = gguf_get_u32(meta, "pocket_tts.mimi.xfmr_num_layers", mi.xfmr_num_layers);
    mi.xfmr_dim_feedforward = gguf_get_u32(meta, "pocket_tts.mimi.xfmr_dim_feedforward", mi.xfmr_dim_feedforward);
    mi.xfmr_context = gguf_get_u32(meta, "pocket_tts.mimi.xfmr_context", mi.xfmr_context);
    mi.xfmr_layer_scale_init = gguf_get_f32(meta, "pocket_tts.mimi.xfmr_layer_scale_init", mi.xfmr_layer_scale_init);

    mi.quant_in_dim = gguf_get_u32(meta, "pocket_tts.mimi.quant_in_dim", mi.quant_in_dim);
    mi.quant_out_dim = gguf_get_u32(meta, "pocket_tts.mimi.quant_out_dim", mi.quant_out_dim);

    // SEANet ratios from array KV
    int ratios_idx = gguf_find_key(meta, "pocket_tts.mimi.seanet_ratios");
    if (ratios_idx >= 0) {
        enum gguf_type arr_type = gguf_get_arr_type(meta, ratios_idx);
        size_t arr_n = gguf_get_arr_n(meta, ratios_idx);
        if (arr_type == GGUF_TYPE_UINT32 && arr_n > 0) {
            mi.seanet_ratios.clear();
            for (size_t i = 0; i < arr_n; i++) {
                mi.seanet_ratios.push_back((int)((const uint32_t*)gguf_get_arr_data(meta, ratios_idx))[i]);
            }
        } else if (arr_type == GGUF_TYPE_INT32 && arr_n > 0) {
            mi.seanet_ratios.clear();
            for (size_t i = 0; i < arr_n; i++) {
                mi.seanet_ratios.push_back((int)((const int32_t*)gguf_get_arr_data(meta, ratios_idx))[i]);
            }
        }
        // Otherwise keep default [6, 5, 4]
    }

    m.has_voice_cloning = gguf_get_u32(meta, "pocket_tts.has_voice_cloning", 0) != 0;

    return true;
}

// ── Tensor loading ─────────────────────────────────────────────────

using TensorMap = std::map<std::string, ggml_tensor*>;

static ggml_tensor* try_get_tensor(const TensorMap& tensors, const char* name) {
    auto it = tensors.find(name);
    return (it != tensors.end()) ? it->second : nullptr;
}

static bool load_flow_lm_tensors(const TensorMap& tensors, pocket_tts_model& m) {
    const auto& h = m.flow_lm_hp;

    m.conditioner_embed = try_get_tensor(tensors, "flow_lm.conditioner.embed.weight");
    m.input_linear = try_get_tensor(tensors, "flow_lm.input_linear.weight");
    m.out_norm_w = try_get_tensor(tensors, "flow_lm.out_norm.weight");
    m.out_norm_b = try_get_tensor(tensors, "flow_lm.out_norm.bias");
    m.out_eos_w = try_get_tensor(tensors, "flow_lm.out_eos.weight");
    m.out_eos_b = try_get_tensor(tensors, "flow_lm.out_eos.bias");
    m.bos_emb = try_get_tensor(tensors, "flow_lm.bos_emb");
    m.bos_before_voice = try_get_tensor(tensors, "flow_lm.bos_before_voice");
    m.emb_std = try_get_tensor(tensors, "flow_lm.emb_std");
    m.emb_mean = try_get_tensor(tensors, "flow_lm.emb_mean");
    m.speaker_proj = try_get_tensor(tensors, "flow_lm.speaker_proj.weight");
    m.cond_sum_bias = try_get_tensor(tensors, "flow_lm.cond_sum_bias");
    m.default_voice = try_get_tensor(tensors, "flow_lm.default_voice");

    // Backbone transformer layers
    m.backbone_layers.resize(h.num_layers);
    for (uint32_t i = 0; i < h.num_layers; i++) {
        auto& L = m.backbone_layers[i];
        char buf[256];

        snprintf(buf, sizeof(buf), "flow_lm.transformer.%u.norm1.weight", i);
        L.attn_norm_w = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.transformer.%u.norm1.bias", i);
        L.attn_norm_b = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.transformer.%u.self_attn.in_proj.weight", i);
        L.attn_in_proj = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.transformer.%u.self_attn.out_proj.weight", i);
        L.attn_out_proj = try_get_tensor(tensors, buf);

        snprintf(buf, sizeof(buf), "flow_lm.transformer.%u.norm2.weight", i);
        L.ffn_norm_w = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.transformer.%u.norm2.bias", i);
        L.ffn_norm_b = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.transformer.%u.linear1.weight", i);
        L.ffn_linear1 = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.transformer.%u.linear2.weight", i);
        L.ffn_linear2 = try_get_tensor(tensors, buf);
    }

    // Flow network (consistency head)
    auto& fn = m.flow_net;
    fn.input_proj = try_get_tensor(tensors, "flow_lm.flow_net.input_proj.weight");
    fn.input_proj_b = try_get_tensor(tensors, "flow_lm.flow_net.input_proj.bias");
    fn.cond_embed = try_get_tensor(tensors, "flow_lm.flow_net.cond_embed.weight");
    fn.cond_embed_b = try_get_tensor(tensors, "flow_lm.flow_net.cond_embed.bias");

    fn.time_embeds.resize(m.flow_head_hp.num_time_conds);
    for (uint32_t t = 0; t < m.flow_head_hp.num_time_conds; t++) {
        auto& te = fn.time_embeds[t];
        char buf[256];
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.time_embed.%u.mlp.0.weight", t);
        te.linear1_w = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.time_embed.%u.mlp.0.bias", t);
        te.linear1_b = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.time_embed.%u.mlp.2.weight", t);
        te.linear2_w = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.time_embed.%u.mlp.2.bias", t);
        te.linear2_b = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.time_embed.%u.mlp.3.alpha", t);
        te.rms_alpha = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.time_embed.%u.freqs", t);
        te.freqs = try_get_tensor(tensors, buf);
    }

    fn.res_blocks.resize(m.flow_head_hp.flow_depth);
    for (uint32_t i = 0; i < m.flow_head_hp.flow_depth; i++) {
        auto& rb = fn.res_blocks[i];
        char buf[256];
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.res_blocks.%u.in_ln.weight", i);
        rb.ln_w = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.res_blocks.%u.in_ln.bias", i);
        rb.ln_b = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.res_blocks.%u.mlp.0.weight", i);
        rb.mlp_linear1 = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.res_blocks.%u.mlp.0.bias", i);
        rb.mlp_linear1_b = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.res_blocks.%u.mlp.2.weight", i);
        rb.mlp_linear2 = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.res_blocks.%u.mlp.2.bias", i);
        rb.mlp_linear2_b = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.res_blocks.%u.adaLN_modulation.1.weight", i);
        rb.ada_linear = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "flow_lm.flow_net.res_blocks.%u.adaLN_modulation.1.bias", i);
        rb.ada_bias = try_get_tensor(tensors, buf);
    }

    fn.final_linear = try_get_tensor(tensors, "flow_lm.flow_net.final_layer.linear.weight");
    fn.final_linear_b = try_get_tensor(tensors, "flow_lm.flow_net.final_layer.linear.bias");
    fn.final_ada = try_get_tensor(tensors, "flow_lm.flow_net.final_layer.adaLN_modulation.1.weight");
    fn.final_ada_b = try_get_tensor(tensors, "flow_lm.flow_net.final_layer.adaLN_modulation.1.bias");

    return m.conditioner_embed != nullptr && m.input_linear != nullptr;
}

static bool load_mimi_decoder_tensors(const TensorMap& tensors, pocket_tts_model& m) {
    const auto& mi = m.mimi_hp;

    // Quantizer projection (Conv1d, kernel=1)
    m.quant_proj_w = try_get_tensor(tensors, "mimi.quantizer.output_proj.weight");

    // Upsample conv (transposed, stride=downsample_stride)
    m.upsample_conv_w = try_get_tensor(tensors, "mimi.upsample.convtr.weight");
    if (!m.upsample_conv_w)
        m.upsample_conv_w = try_get_tensor(tensors, "mimi.upsample.conv.weight");
    m.upsample_conv_b = try_get_tensor(tensors, "mimi.upsample.convtr.bias");
    if (!m.upsample_conv_b)
        m.upsample_conv_b = try_get_tensor(tensors, "mimi.upsample.conv.bias");

    // Decoder transformer
    m.dec_xfmr_input_proj = try_get_tensor(tensors, "mimi.decoder_transformer.input_proj.weight");
    m.dec_xfmr_output_proj = try_get_tensor(tensors, "mimi.decoder_transformer.output_projs.0.weight");

    m.dec_transformer_layers.resize(mi.xfmr_num_layers);
    for (uint32_t i = 0; i < mi.xfmr_num_layers; i++) {
        auto& L = m.dec_transformer_layers[i];
        char buf[256];
        snprintf(buf, sizeof(buf), "mimi.decoder_transformer.transformer.layers.%u.norm1.weight", i);
        L.attn_norm_w = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.decoder_transformer.transformer.layers.%u.norm1.bias", i);
        L.attn_norm_b = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.decoder_transformer.transformer.layers.%u.self_attn.in_proj.weight", i);
        L.attn_in_proj = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.decoder_transformer.transformer.layers.%u.self_attn.out_proj.weight", i);
        L.attn_out_proj = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.decoder_transformer.transformer.layers.%u.norm2.weight", i);
        L.ffn_norm_w = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.decoder_transformer.transformer.layers.%u.norm2.bias", i);
        L.ffn_norm_b = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.decoder_transformer.transformer.layers.%u.linear1.weight", i);
        L.ffn_linear1 = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.decoder_transformer.transformer.layers.%u.linear2.weight", i);
        L.ffn_linear2 = try_get_tensor(tensors, buf);

        snprintf(buf, sizeof(buf), "mimi.decoder_transformer.transformer.layers.%u.layer_scale_1.scale", i);
        L.layer_scale_1 = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.decoder_transformer.transformer.layers.%u.layer_scale_2.scale", i);
        L.layer_scale_2 = try_get_tensor(tensors, buf);
    }

    // SEANet decoder
    auto& sd = m.seanet_dec;
    sd.initial_conv_w = try_get_tensor(tensors, "mimi.decoder.model.0.conv.weight");
    sd.initial_conv_b = try_get_tensor(tensors, "mimi.decoder.model.0.conv.bias");

    // Decoder stages: for each ratio, there's an upsample + residual blocks
    // Layout in model list: [initial_conv, (ELU, ConvTr, ResBlock*n_res)*n_ratios, ELU, final_conv]
    const auto& ratios = mi.seanet_ratios;
    sd.stages.resize(ratios.size());

    // The decoder model list has:
    // [0] = initial conv
    // Then for each ratio i (0..n_ratios-1):
    //   [1 + i*(1+n_res+1)] = ELU
    //   [1 + i*(1+n_res+1) + 1] = ConvTranspose (upsample)
    //   [1 + i*(1+n_res+1) + 2 .. + 2+n_res-1] = ResBlocks
    // [last-1] = ELU
    // [last]   = final conv
    //
    // In practice with n_res=1:
    //   model[0] = conv, model[1] = ELU, model[2] = ConvTr,
    //   model[3] = ResBlock, model[4] = ELU, model[5] = ConvTr, ...
    // etc. Let's compute indices.

    uint32_t n_res = mi.seanet_n_residual_layers;
    uint32_t idx = 1; // after initial conv
    for (size_t s = 0; s < ratios.size(); s++) {
        auto& stage = sd.stages[s];
        // ELU at idx, skip
        idx++; // ELU
        // ConvTranspose at idx
        char buf[256];
        snprintf(buf, sizeof(buf), "mimi.decoder.model.%u.convtr.weight", idx);
        stage.convtr_w = try_get_tensor(tensors, buf);
        if (!stage.convtr_w) {
            snprintf(buf, sizeof(buf), "mimi.decoder.model.%u.conv.weight", idx);
            stage.convtr_w = try_get_tensor(tensors, buf);
        }
        snprintf(buf, sizeof(buf), "mimi.decoder.model.%u.convtr.bias", idx);
        stage.convtr_b = try_get_tensor(tensors, buf);
        if (!stage.convtr_b) {
            snprintf(buf, sizeof(buf), "mimi.decoder.model.%u.conv.bias", idx);
            stage.convtr_b = try_get_tensor(tensors, buf);
        }
        idx++; // ConvTr

        // Residual blocks
        stage.resblocks.resize(n_res);
        for (uint32_t r = 0; r < n_res; r++) {
            auto& rb = stage.resblocks[r];
            // Each resblock has a model list: [ELU, Conv, ELU, Conv]
            // block[0] = ELU, block[1] = Conv (dim->hidden), block[2] = ELU, block[3] = Conv (hidden->dim)
            snprintf(buf, sizeof(buf), "mimi.decoder.model.%u.block.1.conv.weight", idx);
            rb.conv0_w = try_get_tensor(tensors, buf);
            snprintf(buf, sizeof(buf), "mimi.decoder.model.%u.block.1.conv.bias", idx);
            rb.conv0_b = try_get_tensor(tensors, buf);
            snprintf(buf, sizeof(buf), "mimi.decoder.model.%u.block.3.conv.weight", idx);
            rb.conv1_w = try_get_tensor(tensors, buf);
            snprintf(buf, sizeof(buf), "mimi.decoder.model.%u.block.3.conv.bias", idx);
            rb.conv1_b = try_get_tensor(tensors, buf);
            idx++; // ResBlock
        }
    }

    // ELU + final conv
    idx++; // ELU
    char buf[256];
    snprintf(buf, sizeof(buf), "mimi.decoder.model.%u.conv.weight", idx);
    sd.final_conv_w = try_get_tensor(tensors, buf);
    snprintf(buf, sizeof(buf), "mimi.decoder.model.%u.conv.bias", idx);
    sd.final_conv_b = try_get_tensor(tensors, buf);

    return true;
}

static bool load_mimi_encoder_tensors(const TensorMap& tensors, pocket_tts_model& m) {
    if (!m.has_voice_cloning)
        return true;

    const auto& mi = m.mimi_hp;

    m.downsample_conv_w = try_get_tensor(tensors, "mimi.downsample.conv.weight");
    m.downsample_conv_b = try_get_tensor(tensors, "mimi.downsample.conv.bias");

    m.enc_xfmr_input_proj = try_get_tensor(tensors, "mimi.encoder_transformer.input_proj.weight");
    m.enc_xfmr_output_proj = try_get_tensor(tensors, "mimi.encoder_transformer.output_projs.0.weight");

    m.enc_transformer_layers.resize(mi.xfmr_num_layers);
    for (uint32_t i = 0; i < mi.xfmr_num_layers; i++) {
        auto& L = m.enc_transformer_layers[i];
        char buf[256];
        snprintf(buf, sizeof(buf), "mimi.encoder_transformer.transformer.layers.%u.norm1.weight", i);
        L.attn_norm_w = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.encoder_transformer.transformer.layers.%u.norm1.bias", i);
        L.attn_norm_b = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.encoder_transformer.transformer.layers.%u.self_attn.in_proj.weight", i);
        L.attn_in_proj = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.encoder_transformer.transformer.layers.%u.self_attn.out_proj.weight", i);
        L.attn_out_proj = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.encoder_transformer.transformer.layers.%u.norm2.weight", i);
        L.ffn_norm_w = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.encoder_transformer.transformer.layers.%u.norm2.bias", i);
        L.ffn_norm_b = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.encoder_transformer.transformer.layers.%u.linear1.weight", i);
        L.ffn_linear1 = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.encoder_transformer.transformer.layers.%u.linear2.weight", i);
        L.ffn_linear2 = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.encoder_transformer.transformer.layers.%u.layer_scale_1.scale", i);
        L.layer_scale_1 = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.encoder_transformer.transformer.layers.%u.layer_scale_2.scale", i);
        L.layer_scale_2 = try_get_tensor(tensors, buf);
    }

    // SEANet encoder
    auto& se = m.seanet_enc;
    se.initial_conv_w = try_get_tensor(tensors, "mimi.encoder.model.0.conv.weight");
    se.initial_conv_b = try_get_tensor(tensors, "mimi.encoder.model.0.conv.bias");

    // Encoder: ratios are reversed (compared to decoder)
    std::vector<int> enc_ratios(mi.seanet_ratios.rbegin(), mi.seanet_ratios.rend());
    uint32_t n_res = mi.seanet_n_residual_layers;
    se.stages.resize(enc_ratios.size());

    uint32_t idx = 1; // after initial conv
    for (size_t s = 0; s < enc_ratios.size(); s++) {
        auto& stage = se.stages[s];

        // Residual blocks first in encoder
        stage.resblocks.resize(n_res);
        for (uint32_t r = 0; r < n_res; r++) {
            auto& rb = stage.resblocks[r];
            char buf[256];
            snprintf(buf, sizeof(buf), "mimi.encoder.model.%u.block.1.conv.weight", idx);
            rb.conv0_w = try_get_tensor(tensors, buf);
            snprintf(buf, sizeof(buf), "mimi.encoder.model.%u.block.1.conv.bias", idx);
            rb.conv0_b = try_get_tensor(tensors, buf);
            snprintf(buf, sizeof(buf), "mimi.encoder.model.%u.block.3.conv.weight", idx);
            rb.conv1_w = try_get_tensor(tensors, buf);
            snprintf(buf, sizeof(buf), "mimi.encoder.model.%u.block.3.conv.bias", idx);
            rb.conv1_b = try_get_tensor(tensors, buf);
            idx++;
        }

        // ELU + downsampling conv
        idx++; // ELU
        char buf[256];
        snprintf(buf, sizeof(buf), "mimi.encoder.model.%u.conv.weight", idx);
        stage.conv_w = try_get_tensor(tensors, buf);
        snprintf(buf, sizeof(buf), "mimi.encoder.model.%u.conv.bias", idx);
        stage.conv_b = try_get_tensor(tensors, buf);
        idx++;
    }

    // ELU + final conv
    idx++; // ELU
    char buf[256];
    snprintf(buf, sizeof(buf), "mimi.encoder.model.%u.conv.weight", idx);
    se.final_conv_w = try_get_tensor(tensors, buf);
    snprintf(buf, sizeof(buf), "mimi.encoder.model.%u.conv.bias", idx);
    se.final_conv_b = try_get_tensor(tensors, buf);

    return true;
}

// ── SentencePiece tokenizer loading ───────────────────────────────
// Load tokenizer.ggml.tokens + tokenizer.ggml.scores arrays from GGUF
// (standard GGUF vocab pattern, written by the converter).

static bool load_tokenizer(struct gguf_context* meta, struct ggml_context* /*ggml_ctx*/, pocket_tts_model& m) {
    int tidx = gguf_find_key(meta, "tokenizer.ggml.tokens");
    if (tidx < 0) {
        fprintf(stderr, "pocket_tts: warning: no tokenizer.ggml.tokens in GGUF\n");
        return false;
    }
    int n = (int)gguf_get_arr_n(meta, tidx);
    m.id_to_token.resize(n);
    for (int i = 0; i < n; i++) {
        m.id_to_token[i] = gguf_get_arr_str(meta, tidx, i);
        m.token_to_id[m.id_to_token[i]] = i;
    }

    int sidx = gguf_find_key(meta, "tokenizer.ggml.scores");
    if (sidx >= 0) {
        int ns = (int)gguf_get_arr_n(meta, sidx);
        m.spm_scores.resize(ns);
        const float* sp = (const float*)gguf_get_arr_data(meta, sidx);
        for (int i = 0; i < ns; i++)
            m.spm_scores[i] = sp[i];
    }

    // Find <unk> token ID
    auto it = m.token_to_id.find("<unk>");
    m.unk_id = (it != m.token_to_id.end()) ? it->second : 0;

    return n > 0;
}

// ── Forward pass building blocks ───────────────────────────────────
//
// Eager CPU implementation for the AR loop (backbone + flow head) since
// each step depends on the previous output. The Mimi decoder uses a
// single ggml graph for the full sequence.

// ── Eager math helpers ────────────────────────────────────────────

// F16-to-F32 dequantization cache: avoids repeated conversion.
// We store dequantized buffers keyed by tensor data pointer.
static std::unordered_map<const void*, std::vector<float>> g_f16_cache;

static inline float* tensor_f32_data(ggml_tensor* t) {
    if (!t)
        return nullptr;
    if (t->type == GGML_TYPE_F32) {
        return (float*)t->data;
    }
    // F16: dequantize to cache
    auto it = g_f16_cache.find(t->data);
    if (it != g_f16_cache.end()) {
        return it->second.data();
    }
    auto& buf = g_f16_cache[t->data];
    buf = core_cpu::to_f32(t); // F32/F16/quantized-safe (no raw ->data read)
    return buf.data();
}

static inline void vec_copy(float* dst, const float* src, int n) {
    memcpy(dst, src, n * sizeof(float));
}

static inline void vec_add(float* dst, const float* a, const float* b, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = a[i] + b[i];
}

static inline void vec_mul(float* dst, const float* a, const float* b, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = a[i] * b[i];
}

static inline void vec_scale(float* dst, const float* src, float s, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = src[i] * s;
}

static inline void vec_fma(float* dst, const float* x, float a, int n) {
    for (int i = 0; i < n; i++)
        dst[i] += x[i] * a;
}

static inline float vec_dot(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}

static inline void vec_zero(float* dst, int n) {
    memset(dst, 0, n * sizeof(float));
}

static inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float gelu_f(float x) {
    // tanh approximation of the GELU, as in the original (approximate="tanh")
    return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}

// LayerNorm: affine or non-affine
static void layer_norm(float* out, const float* x, int dim, const float* w, const float* b, float eps = 1e-5f) {
    float mean = 0.0f;
    for (int i = 0; i < dim; i++)
        mean += x[i];
    mean /= dim;
    float var = 0.0f;
    for (int i = 0; i < dim; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= dim;
    float inv_std = 1.0f / std::sqrt(var + eps);
    if (w && b) {
        for (int i = 0; i < dim; i++)
            out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    } else if (w) {
        for (int i = 0; i < dim; i++)
            out[i] = (x[i] - mean) * inv_std * w[i];
    } else {
        for (int i = 0; i < dim; i++)
            out[i] = (x[i] - mean) * inv_std;
    }
}

// Pocket-tts "RMSNorm": x * alpha / sqrt(var(x) + eps).
// NOTE: despite the name, this uses variance (mean-subtracted), NOT mean(x²),
// matching the reference _rms_norm which calls torch.var(dim=-1, correction=1).
static void rms_norm(float* out, const float* x, const float* alpha, int dim, float eps = 1e-5f,
                     bool uncentered = false) {
    if (uncentered) {
        float ms = 0.0f;
        for (int i = 0; i < dim; i++)
            ms += x[i] * x[i];
        ms /= (float)dim;
        float inv_rms = 1.0f / std::sqrt(ms + eps);
        for (int i = 0; i < dim; i++)
            out[i] = x[i] * inv_rms * alpha[i];
        return;
    }
    float mean = 0.0f;
    for (int i = 0; i < dim; i++)
        mean += x[i];
    mean /= dim;
    float var = 0.0f;
    for (int i = 0; i < dim; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= (dim - 1); // Bessel's correction (torch default)
    float inv_std = 1.0f / std::sqrt(var + eps);
    for (int i = 0; i < dim; i++)
        out[i] = x[i] * inv_std * alpha[i];
}

// Linear: out = W @ x + b   (W is row-major: [out_dim, in_dim])
static void linear_f32(float* out, const float* x, ggml_tensor* W, ggml_tensor* bias, int out_dim, int in_dim) {
    const float* w_data = tensor_f32_data(W);
    for (int o = 0; o < out_dim; o++) {
        out[o] = vec_dot(&w_data[o * in_dim], x, in_dim);
    }
    if (bias) {
        const float* b_data = tensor_f32_data(bias);
        for (int o = 0; o < out_dim; o++)
            out[o] += b_data[o];
    }
}

// §224: CRISPASR_POCKET_MIMI_SCALAR=1 restores the eager per-timestep /
// per-conv scalar mimi paths (A/B ground truth for the batched ggml ones).
static bool pocket_mimi_scalar() {
    static const bool v = [] {
        const char* e = std::getenv("CRISPASR_POCKET_MIMI_SCALAR");
        return e && *e && *e != '0';
    }();
    return v;
}

static ggml_backend_t pocket_cpu_backend(pocket_tts_context* pctx); // defined above

// Batched linear: out[M, out_dim] = x[M, in_dim] @ W^T (+ bias), through one
// ggml mul_mat on the native (F16) weight — replaces M scalar linear_f32
// calls in the bulk mimi paths (weights read once, SIMD kernels, threads).
static void linear_batch_ggml(pocket_tts_context* pctx, float* out, const float* x, ggml_tensor* W, ggml_tensor* bias,
                              int M, int out_dim, int in_dim) {
    ggml_backend_t be = pocket_cpu_backend(pctx);
    size_t mem = ggml_tensor_overhead() * 10 + ggml_graph_overhead();
    struct ggml_init_params gp = {mem, nullptr, true};
    ggml_context* c0 = ggml_init(gp);
    ggml_tensor* inp = ggml_new_tensor_2d(c0, GGML_TYPE_F32, in_dim, M);
    ggml_set_input(inp);
    ggml_tensor* cur = ggml_mul_mat(c0, W, inp); // (out_dim, M) — row-major (M, out_dim)
    if (bias) {
        ggml_tensor* b = bias->type == GGML_TYPE_F32 ? bias : ggml_cast(c0, bias, GGML_TYPE_F32);
        cur = ggml_add(c0, cur, b);
    }
    ggml_set_output(cur);
    ggml_cgraph* gf = ggml_new_graph(c0);
    ggml_build_forward_expand(gf, cur);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (ggml_gallocr_alloc_graph(ga, gf)) {
        ggml_backend_tensor_set(inp, x, 0, (size_t)M * in_dim * sizeof(float));
        if (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS)
            ggml_backend_tensor_get(cur, out, 0, (size_t)M * out_dim * sizeof(float));
    }
    ggml_gallocr_free(ga);
    ggml_free(c0);
}

// RoPE: apply rotary embedding to a single vector (head_dim,) at position pos.
// Uses interleaved complex pairs: vec[2i]=real, vec[2i+1]=imag
// (matching the Kyutai/Moshi convention used by both FlowLM and Mimi).
// freq[i] = exp(-i / (D/2) * ln(max_period)) = max_period^(-2i/D)
static void apply_rope_inplace(float* vec, int head_dim, int pos, float max_period) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        double freq = std::exp(-(double)i / half * std::log((double)max_period));
        double angle = (double)pos * freq;
        float cos_val = (float)std::cos(angle);
        float sin_val = (float)std::sin(angle);
        float xr = vec[2 * i];     // real
        float xi = vec[2 * i + 1]; // imag
        vec[2 * i] = xr * cos_val - xi * sin_val;
        vec[2 * i + 1] = xr * sin_val + xi * cos_val;
    }
}

// ── KV cache management ───────────────────────────────────────────

static void kv_cache_init(pocket_tts_kv_cache& kv, int n_layers, int max_seq, int n_heads, int head_dim) {
    kv.n_layers = n_layers;
    kv.max_seq = max_seq;
    kv.n_heads = n_heads;
    kv.head_dim = head_dim;
    kv.offset = 0;
    size_t total = (size_t)n_layers * max_seq * n_heads * head_dim;
    kv.k.resize(total, 0.0f);
    kv.v.resize(total, 0.0f);
}

static void kv_live_free(pocket_tts_kv_cache& kv) {
    if (kv.live_buf)
        ggml_backend_buffer_free(kv.live_buf);
    if (kv.live_ctx)
        ggml_free(kv.live_ctx);
    kv.live_buf = nullptr;
    kv.live_ctx = nullptr;
    kv.live_k = kv.live_v = nullptr;
    kv.n_live = 0;
}

static void kv_cache_reset(pocket_tts_kv_cache& kv) {
    kv.offset = 0;
    kv.n_live = 0;
}

// Get pointer to K[layer][pos][head][0]
static float* kv_k_ptr(pocket_tts_kv_cache& kv, int layer, int pos) {
    size_t stride_layer = (size_t)kv.max_seq * kv.n_heads * kv.head_dim;
    size_t stride_pos = (size_t)kv.n_heads * kv.head_dim;
    return &kv.k[layer * stride_layer + pos * stride_pos];
}

static float* kv_v_ptr(pocket_tts_kv_cache& kv, int layer, int pos) {
    size_t stride_layer = (size_t)kv.max_seq * kv.n_heads * kv.head_dim;
    size_t stride_pos = (size_t)kv.n_heads * kv.head_dim;
    return &kv.v[layer * stride_layer + pos * stride_pos];
}

// Makes the backend copy of the cache hold every position before `offset`; the ones the host wrote (a prepared
// voice) are uploaded. False if out of memory.
static bool kv_live_sync(pocket_tts_kv_cache& kv, ggml_backend_t backend) {
    if (!kv.live_k || kv.live_k->ne[1] < kv.max_seq) {
        kv_live_free(kv);
        kv.live_ctx = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
        if (!kv.live_ctx)
            return false;
        kv.live_k = ggml_new_tensor_4d(kv.live_ctx, GGML_TYPE_F32, kv.head_dim, kv.max_seq, kv.n_heads, kv.n_layers);
        kv.live_v = ggml_dup_tensor(kv.live_ctx, kv.live_k);
        kv.live_buf = ggml_backend_alloc_ctx_tensors(kv.live_ctx, backend);
        if (!kv.live_buf) {
            kv_live_free(kv);
            return false;
        }
    }
    const size_t row = (size_t)kv.head_dim * sizeof(float);
    for (int l = 0; l < kv.n_layers && kv.n_live < kv.offset; l++)
        for (int p = kv.n_live; p < kv.offset; p++)
            for (int h = 0; h < kv.n_heads; h++) {
                const size_t at = l * kv.live_k->nb[3] + h * kv.live_k->nb[2] + p * kv.live_k->nb[1];
                ggml_backend_tensor_set(kv.live_k, kv_k_ptr(kv, l, p) + h * kv.head_dim, at, row);
                ggml_backend_tensor_set(kv.live_v, kv_v_ptr(kv, l, p) + h * kv.head_dim, at, row);
            }
    kv.n_live = kv.offset;
    return true;
}

// ── Backbone forward (ggml graph) ─────────────────────────────────

// Build and compute a ggml graph over the next n positions.
// Takes their input embeddings x_in (D, n), attends to all past KV entries,
// writes new K/V to the cache, and returns the LayerNormed output (D,) of the last one. With view_kv the cache
// stays on the backend and is read in place, instead of uploading all of it from the host on every step. More
// than one position needs that cache: false, with nothing done, if there is none.
static bool backbone_forward_ggml(pocket_tts_context* pctx, const float* x_in, int n, float* out, bool view_kv) {
    const auto& m = pctx->model;
    const auto& hp = m.flow_lm_hp;
    const int D = (int)hp.d_model;
    const int NH = (int)hp.num_heads;
    const int HD = (int)hp.head_dim();
    const int FF = (int)hp.ff_dim();
    const int NL = (int)hp.num_layers;
    const int pos = pctx->backbone_kv.offset;
    const int seq_len = pos + n; // attend over everything up to the last new position
    auto& kv = pctx->backbone_kv;
    const bool live = view_kv && kv_live_sync(kv, pctx->backend);
    if (n > 1 && !live)
        return false;

    // Build graph
    const size_t graph_nodes = 4096;
    const size_t buf_size = ggml_tensor_overhead() * graph_nodes + ggml_graph_overhead_custom(graph_nodes, false);
    std::vector<uint8_t> compute_meta(buf_size);

    struct ggml_init_params gp = {compute_meta.size(), compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(gp);

    // Input: token embeddings (D, n)
    ggml_tensor* inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, D, n);
    ggml_set_name(inp, "x_in");
    ggml_set_input(inp);

    // Positions for RoPE
    ggml_tensor* pos_tensor = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
    ggml_set_name(pos_tensor, "pos");
    ggml_set_input(pos_tensor);

    // Causal mask. A single position attends to all of the cache and needs none.
    ggml_tensor* mask = nullptr;
    if (n > 1) {
        mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, seq_len, n);
        ggml_set_name(mask, "mask");
        ggml_set_input(mask);
    }

    // Past K/V tensors per layer: (HD, pos, NH) — only if pos > 0
    // We'll create input tensors for past K/V and output tensors for new K/V
    struct layer_kv_io {
        ggml_tensor* past_k; // (HD, pos, NH) or nullptr if pos==0
        ggml_tensor* past_v;
        ggml_tensor* new_k; // (HD, 1, NH) — output
        ggml_tensor* new_v;
    };
    std::vector<layer_kv_io> kv_io(NL);

    for (int l = 0; l < NL; l++) {
        char name[64];
        if (pos > 0 && !live) {
            snprintf(name, sizeof(name), "past_k_%d", l);
            kv_io[l].past_k = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, HD, pos, NH);
            ggml_set_name(kv_io[l].past_k, name);
            ggml_set_input(kv_io[l].past_k);

            snprintf(name, sizeof(name), "past_v_%d", l);
            kv_io[l].past_v = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, HD, pos, NH);
            ggml_set_name(kv_io[l].past_v, name);
            ggml_set_input(kv_io[l].past_v);
        } else {
            kv_io[l].past_k = nullptr;
            kv_io[l].past_v = nullptr;
        }
    }

    ggml_tensor* x = inp; // (D, n)

    for (int l = 0; l < NL; l++) {
        const auto& L = m.backbone_layers[l];
        ggml_tensor* residual = x;

        // Pre-norm LayerNorm
        ggml_tensor* h = ggml_norm(ctx0, x, 1e-5f);
        if (L.attn_norm_w)
            h = ggml_mul(ctx0, h, L.attn_norm_w);
        if (L.attn_norm_b)
            h = ggml_add(ctx0, h, L.attn_norm_b);

        // QKV: (3*D, D) @ (D, n) -> (3*D, n)
        ggml_tensor* qkv = ggml_mul_mat(ctx0, L.attn_in_proj, h);

        // Split Q, K, V: each (D, n)
        ggml_tensor* Q = ggml_view_2d(ctx0, qkv, D, n, qkv->nb[1], 0);
        ggml_tensor* K_cur = ggml_view_2d(ctx0, qkv, D, n, qkv->nb[1], (size_t)D * ggml_type_size(qkv->type));
        ggml_tensor* V_cur = ggml_view_2d(ctx0, qkv, D, n, qkv->nb[1], (size_t)2 * D * ggml_type_size(qkv->type));

        // Reshape to (HD, NH, n) for RoPE
        Q = ggml_reshape_3d(ctx0, ggml_cont(ctx0, Q), HD, NH, n);
        K_cur = ggml_reshape_3d(ctx0, ggml_cont(ctx0, K_cur), HD, NH, n);
        V_cur = ggml_reshape_3d(ctx0, ggml_cont(ctx0, V_cur), HD, NH, n);

        // RoPE (backbone uses max_period which may differ from 10000)
        Q = ggml_rope_ext(ctx0, Q, pos_tensor, nullptr, HD, GGML_ROPE_TYPE_NORMAL, 0, (float)hp.max_period, 1.0f, 0.0f,
                          1.0f, 0.0f, 0.0f);
        K_cur = ggml_rope_ext(ctx0, K_cur, pos_tensor, nullptr, HD, GGML_ROPE_TYPE_NORMAL, 0, (float)hp.max_period,
                              1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // After RoPE: Q, K_cur, V_cur are (HD, NH, n).
        // Permute to (HD, n, NH) for concat with past KV (HD, pos, NH).
        K_cur = ggml_cont(ctx0, ggml_permute(ctx0, K_cur, 0, 2, 1, 3)); // (HD, n, NH)
        V_cur = ggml_cont(ctx0, ggml_permute(ctx0, V_cur, 0, 2, 1, 3));

        // Mark new K/V as outputs (after permute, layout = (HD, n, NH)), or write them to the live cache.
        auto live_view = [&](ggml_tensor* cache, int first, int count) {
            return ggml_view_3d(ctx0, cache, HD, count, NH, cache->nb[1], cache->nb[2],
                                l * cache->nb[3] + first * cache->nb[1]);
        };
        if (live) {
            kv_io[l].new_k = ggml_cpy(ctx0, K_cur, live_view(kv.live_k, pos, n));
            kv_io[l].new_v = ggml_cpy(ctx0, V_cur, live_view(kv.live_v, pos, n));
        } else {
            char name[64];
            snprintf(name, sizeof(name), "new_k_%d", l);
            kv_io[l].new_k = ggml_cont(ctx0, K_cur);
            ggml_set_name(kv_io[l].new_k, name);
            ggml_set_output(kv_io[l].new_k);

            snprintf(name, sizeof(name), "new_v_%d", l);
            kv_io[l].new_v = ggml_cont(ctx0, V_cur);
            ggml_set_name(kv_io[l].new_v, name);
            ggml_set_output(kv_io[l].new_v);
        }

        // Concat past K/V with current for attention
        ggml_tensor* K_full;
        ggml_tensor* V_full;
        if (live) {
            K_full = live_view(kv.live_k, 0, seq_len);
            V_full = live_view(kv.live_v, 0, seq_len);
        } else if (pos > 0) {
            K_full = ggml_concat(ctx0, kv_io[l].past_k, K_cur, 1); // (HD, seq_len, NH)
            V_full = ggml_concat(ctx0, kv_io[l].past_v, V_cur, 1);
        } else {
            K_full = K_cur; // (HD, 1, NH)
            V_full = V_cur;
        }

        // Permute Q for flash_attn: (HD, NH, n) -> (HD, n, NH)
        Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3)); // (HD, n, NH)
        // K_full, V_full already in (HD, T, NH) layout

        // Causal attention
        float scale = 1.0f / sqrtf((float)HD);
        ggml_tensor* attn = ggml_flash_attn_ext(ctx0, Q, K_full, V_full, mask, scale, 0.0f, 0.0f);

        // Output: (HD, NH, n) -> (D, n)
        attn = ggml_reshape_2d(ctx0, attn, D, n);

        // Output projection
        attn = ggml_mul_mat(ctx0, L.attn_out_proj, attn);

        x = ggml_add(ctx0, residual, attn);

        // FFN
        residual = x;
        h = ggml_norm(ctx0, x, 1e-5f);
        if (L.ffn_norm_w)
            h = ggml_mul(ctx0, h, L.ffn_norm_w);
        if (L.ffn_norm_b)
            h = ggml_add(ctx0, h, L.ffn_norm_b);

        h = ggml_mul_mat(ctx0, L.ffn_linear1, h); // (FF, n)
        h = ggml_gelu(ctx0, h);
        h = ggml_mul_mat(ctx0, L.ffn_linear2, h); // (D, n)

        x = ggml_add(ctx0, residual, h);
    }

    // Only the last position is read.
    if (n > 1)
        x = ggml_view_2d(ctx0, x, D, 1, x->nb[1], (size_t)(n - 1) * x->nb[1]);

    // Final LayerNorm
    x = ggml_norm(ctx0, x, 1e-5f);
    if (m.out_norm_w)
        x = ggml_mul(ctx0, x, m.out_norm_w);
    if (m.out_norm_b)
        x = ggml_add(ctx0, x, m.out_norm_b);

    ggml_set_name(x, "backbone_out");
    ggml_set_output(x);

    // Build graph — expand main output + all new_k/new_v outputs
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, graph_nodes, false);
    if (!live)
        ggml_build_forward_expand(gf, x);
    // Live cache: in layer order, every write lands ahead of its reads.
    for (int l = 0; l < NL; l++) {
        ggml_build_forward_expand(gf, kv_io[l].new_k);
        ggml_build_forward_expand(gf, kv_io[l].new_v);
    }
    ggml_build_forward_expand(gf, x);

    // Allocate via scheduler
    ggml_backend_sched_reset(pctx->sched);
    if (!ggml_backend_sched_alloc_graph(pctx->sched, gf)) {
        fprintf(stderr, "pocket_tts: backbone_forward_ggml: alloc failed\n");
        ggml_free(ctx0);
        memset(out, 0, D * sizeof(float));
        return true;
    }

    // Set inputs
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "x_in"), x_in, 0, (size_t)n * D * sizeof(float));
    std::vector<int32_t> positions(n);
    std::iota(positions.begin(), positions.end(), pos);
    ggml_backend_tensor_set(pos_tensor, positions.data(), 0, n * sizeof(int32_t));
    if (mask) {
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), hidden = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> data((size_t)n * seq_len, zero);
        for (int i = 0; i < n; i++)
            std::fill(data.begin() + (size_t)i * seq_len + pos + i + 1, data.begin() + (size_t)(i + 1) * seq_len,
                      hidden);
        ggml_backend_tensor_set(mask, data.data(), 0, data.size() * sizeof(ggml_fp16_t));
    }

    // Upload past K/V from host cache
    for (int l = 0; l < NL && !live; l++) {
        if (pos > 0) {
            size_t stride_layer = (size_t)kv.max_seq * NH * HD;
            std::vector<float> k_reorder((size_t)NH * pos * HD);
            std::vector<float> v_reorder((size_t)NH * pos * HD);
            for (int h = 0; h < NH; h++) {
                for (int p = 0; p < pos; p++) {
                    for (int d = 0; d < HD; d++) {
                        k_reorder[(size_t)h * pos * HD + p * HD + d] =
                            kv.k[l * stride_layer + (size_t)p * NH * HD + h * HD + d];
                        v_reorder[(size_t)h * pos * HD + p * HD + d] =
                            kv.v[l * stride_layer + (size_t)p * NH * HD + h * HD + d];
                    }
                }
            }
            char name[64];
            snprintf(name, sizeof(name), "past_k_%d", l);
            ggml_backend_tensor_set(ggml_graph_get_tensor(gf, name), k_reorder.data(), 0,
                                    k_reorder.size() * sizeof(float));
            snprintf(name, sizeof(name), "past_v_%d", l);
            ggml_backend_tensor_set(ggml_graph_get_tensor(gf, name), v_reorder.data(), 0,
                                    v_reorder.size() * sizeof(float));
        }
    }

    // Compute via scheduler
    if (ggml_backend_sched_graph_compute(pctx->sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "pocket_tts: backbone_forward_ggml: compute failed\n");
        ggml_free(ctx0);
        memset(out, 0, D * sizeof(float));
        return true;
    }

    // Read backbone output
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "backbone_out"), out, 0, D * sizeof(float));

    if (live)
        kv.n_live = pos + n;

    // Read new K/V and store in host cache
    for (int l = 0; l < NL && !live; l++) {
        std::vector<float> new_k(NH * HD), new_v(NH * HD);
        char name[64];
        snprintf(name, sizeof(name), "new_k_%d", l);
        ggml_backend_tensor_get(ggml_graph_get_tensor(gf, name), new_k.data(), 0, new_k.size() * sizeof(float));
        snprintf(name, sizeof(name), "new_v_%d", l);
        ggml_backend_tensor_get(ggml_graph_get_tensor(gf, name), new_v.data(), 0, new_v.size() * sizeof(float));

        float* k_slot = kv_k_ptr(kv, l, pos);
        float* v_slot = kv_v_ptr(kv, l, pos);
        memcpy(k_slot, new_k.data(), new_k.size() * sizeof(float));
        memcpy(v_slot, new_v.data(), new_v.size() * sizeof(float));
    }

    ggml_free(ctx0);
    return true;
}

// ── Backbone forward: single position (AR step, legacy manual) ────

// Process a single input position through the 6-layer transformer,
// using the KV cache for attending to all previous positions.
// Input: x_in (d_model,) — the input embedding for this position.
// Output: out (d_model,) — the LayerNormed hidden state.
static void backbone_forward_step(pocket_tts_context* pctx, const float* x_in, float* out) {
    const auto& m = pctx->model;
    const auto& hp = m.flow_lm_hp;
    const int D = (int)hp.d_model;
    const int NH = (int)hp.num_heads;
    const int HD = (int)hp.head_dim();
    const int FF = (int)hp.ff_dim();
    const int NL = (int)hp.num_layers;
    const int pos = pctx->backbone_kv.offset;

    // Working buffers (stack-allocated for typical sizes: D=1024, FF=4096)
    std::vector<float> residual(D), normed(D), qkv(3 * D);
    std::vector<float> attn_out(D), ff_h(FF), ff_out(D);
    std::vector<float> cur(D);

    vec_copy(cur.data(), x_in, D);

    for (int l = 0; l < NL; l++) {
        const auto& L = m.backbone_layers[l];

        // ─ Self-attention with pre-norm ─
        vec_copy(residual.data(), cur.data(), D);

        // LayerNorm (pre-norm)
        layer_norm(normed.data(), cur.data(), D, tensor_f32_data(L.attn_norm_w), tensor_f32_data(L.attn_norm_b));

        // QKV projection (fused: in_proj is (3*D, D))
        linear_f32(qkv.data(), normed.data(), L.attn_in_proj, nullptr, 3 * D, D);

        float* Q = qkv.data();
        float* K = qkv.data() + D;
        float* V = qkv.data() + 2 * D;

        // Apply RoPE to Q and K (per head)
        for (int h = 0; h < NH; h++) {
            apply_rope_inplace(&Q[h * HD], HD, pos, (float)hp.max_period);
            apply_rope_inplace(&K[h * HD], HD, pos, (float)hp.max_period);
        }

        // Store K, V in cache
        float* k_slot = kv_k_ptr(pctx->backbone_kv, l, pos);
        float* v_slot = kv_v_ptr(pctx->backbone_kv, l, pos);
        vec_copy(k_slot, K, D);
        vec_copy(v_slot, V, D);

        // Causal attention: attend over positions [0..pos]
        int seq_len = pos + 1;
        vec_zero(attn_out.data(), D);

        for (int h = 0; h < NH; h++) {
            // Compute attention scores for this head
            std::vector<float> scores(seq_len);
            float scale = 1.0f / std::sqrt((float)HD);
            for (int p = 0; p < seq_len; p++) {
                float* kp = kv_k_ptr(pctx->backbone_kv, l, p);
                scores[p] = vec_dot(&Q[h * HD], &kp[h * HD], HD) * scale;
            }
            // Softmax
            float max_s = *std::max_element(scores.begin(), scores.end());
            float sum_exp = 0.0f;
            for (int p = 0; p < seq_len; p++) {
                scores[p] = std::exp(scores[p] - max_s);
                sum_exp += scores[p];
            }
            for (int p = 0; p < seq_len; p++)
                scores[p] /= sum_exp;

            // Weighted sum of V
            for (int p = 0; p < seq_len; p++) {
                float* vp = kv_v_ptr(pctx->backbone_kv, l, p);
                vec_fma(&attn_out[h * HD], &vp[h * HD], scores[p], HD);
            }
        }

        // Output projection (out_proj is (D, D))
        std::vector<float> proj_out(D);
        linear_f32(proj_out.data(), attn_out.data(), L.attn_out_proj, nullptr, D, D);

        // Residual
        vec_add(cur.data(), residual.data(), proj_out.data(), D);

        // ─ FFN with pre-norm ─
        vec_copy(residual.data(), cur.data(), D);

        // LayerNorm
        layer_norm(normed.data(), cur.data(), D, tensor_f32_data(L.ffn_norm_w), tensor_f32_data(L.ffn_norm_b));

        // FFN: Linear(D -> FF) -> GELU -> Linear(FF -> D)
        linear_f32(ff_h.data(), normed.data(), L.ffn_linear1, nullptr, FF, D);
        for (int i = 0; i < FF; i++)
            ff_h[i] = gelu_f(ff_h[i]);
        linear_f32(ff_out.data(), ff_h.data(), L.ffn_linear2, nullptr, D, FF);

        // Residual
        vec_add(cur.data(), residual.data(), ff_out.data(), D);
    }

    // Final LayerNorm (out_norm)
    layer_norm(out, cur.data(), D, tensor_f32_data(m.out_norm_w), tensor_f32_data(m.out_norm_b));
}

// Run n input embeddings (D, n) through the backbone, append them to its cache and return the output (D,) of the
// last one. CRISPASR_POCKET_MANUAL_BACKBONE=1 takes the manual path.
static void backbone_run(pocket_tts_context* pctx, const float* x_in, int n, float* out) {
    const int D = (int)pctx->model.flow_lm_hp.d_model;
    const int max_batch = 128;
    const bool manual = crispasr_env::get("CRISPASR_POCKET_MANUAL_BACKBONE") != nullptr;
    const bool view_kv = !manual && core_attn::view_kv_enabled(pctx->backend, nullptr, false);
    for (int done = 0; done < n;) {
        const float* x = x_in + (size_t)done * D;
        int batch = view_kv ? std::min(n - done, max_batch) : 1;
        if (manual) {
            backbone_forward_step(pctx, x, out);
        } else if (!backbone_forward_ggml(pctx, x, batch, out, view_kv)) {
            batch = 1;
            backbone_forward_ggml(pctx, x, 1, out, false);
        }
        pctx->backbone_kv.offset += batch;
        done += batch;
    }
}

// ── Flow net (consistency head) forward ───────────────────────────

// Compute timestep embedding for a single scalar t using learned MLP.
// freqs: (half_dim,), linear1: (flow_dim, freq_embed_size), etc.
static void compute_timestep_emb(float* out, float t_val, const pocket_tts_flow_net::timestep_embedder& te,
                                 int freq_embed_size, int flow_dim, bool uncentered_rms = false) {
    int half = freq_embed_size / 2;
    const float* freqs = tensor_f32_data(te.freqs);

    // Compute sinusoidal: args = t * freqs, then cos(args), sin(args), concat
    std::vector<float> sincos(freq_embed_size);
    for (int i = 0; i < half; i++) {
        float angle = t_val * freqs[i];
        sincos[i] = (float)std::cos(angle);
        sincos[i + half] = (float)std::sin(angle);
    }

    // MLP: linear1 -> SiLU -> linear2 -> RMSNorm
    std::vector<float> h1(flow_dim), h2(flow_dim);
    linear_f32(h1.data(), sincos.data(), te.linear1_w, te.linear1_b, flow_dim, freq_embed_size);
    for (int i = 0; i < flow_dim; i++)
        h1[i] = silu_f(h1[i]);
    linear_f32(h2.data(), h1.data(), te.linear2_w, te.linear2_b, flow_dim, flow_dim);
    rms_norm(out, h2.data(), tensor_f32_data(te.rms_alpha), flow_dim, 1e-5f, uncentered_rms);
}

// Mean of the embeddings of the two timesteps, (flow_dim,).
static void flow_net_timesteps(const pocket_tts_model& m, float s_val, float t_val, float* out) {
    const int FD = (int)m.flow_head_hp.flow_dim, FES = (int)m.flow_head_hp.freq_embed_size;
    const bool uncentered_rms = m.flow_lm_hp.time_rms_norm_uncentered != 0;
    std::vector<float> te0(FD), te1(FD);
    compute_timestep_emb(te0.data(), s_val, m.flow_net.time_embeds[0], FES, FD, uncentered_rms);
    compute_timestep_emb(te1.data(), t_val, m.flow_net.time_embeds[1], FES, FD, uncentered_rms);
    for (int i = 0; i < FD; i++)
        out[i] = (te0[i] + te1[i]) * 0.5f;
}

// CRISPASR_POCKET_FLOW_SCALAR=1 evaluates the flow network with the scalar loops of flow_net_eval.
static bool pocket_flow_scalar() {
    const char* e = crispasr_env::get("CRISPASR_POCKET_FLOW_SCALAR");
    return e && *e && *e != '0';
}

static void flow_graph_free(pocket_tts_flow_graph& g) {
    if (g.alloc)
        ggml_gallocr_free(g.alloc);
    if (g.ctx)
        ggml_free(g.ctx);
    if (g.buf_w)
        ggml_backend_buffer_free(g.buf_w);
    if (g.ctx_w)
        ggml_free(g.ctx_w);
    g = {};
}

static bool flow_graph_build(pocket_tts_context* pctx) {
    auto& g = pctx->flow_graph;
    if (g.gf)
        return true;
    if (g.failed)
        return false;
    g.failed = true;
    const auto& m = pctx->model;
    const auto& fn = m.flow_net;
    const size_t max_nodes = 64 * (fn.res_blocks.size() + 1);
    ggml_backend_t be = pctx->backend_cpu;

    // F32 copies of what the graph cannot use as it is: biases in F16, and quantized weights, which would round
    // the input. ggml here multiplies F16 weights with the F32 input unrounded.
    std::vector<std::pair<ggml_tensor*, ggml_tensor*>> copies;
    g.ctx_w = ggml_init({max_nodes * ggml_tensor_overhead(), nullptr, true});
    g.ctx =
        ggml_init({max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false), nullptr, true});
    if (!g.ctx_w || !g.ctx)
        return false;
    ggml_context* c = g.ctx;
    auto f32 = [&](ggml_tensor* t) {
        if (t->type == GGML_TYPE_F32)
            return t;
        copies.emplace_back(ggml_new_tensor(g.ctx_w, GGML_TYPE_F32, ggml_n_dims(t), t->ne), t);
        return copies.back().first;
    };
    auto linear = [&](ggml_tensor* w, ggml_tensor* b, ggml_tensor* x) {
        x = ggml_mul_mat(c, w->type == GGML_TYPE_F16 ? w : f32(w), x);
        return b ? ggml_add(c, x, f32(b)) : x;
    };
    // x * (1 + scale) + shift, the two halves of `ada` that follow each other from `shift` on
    auto modulate = [&](ggml_tensor* x, ggml_tensor* ada) {
        const int64_t n = x->ne[0];
        ggml_tensor* shift = ggml_view_1d(c, ada, n, 0);
        ggml_tensor* scale = ggml_view_1d(c, ada, n, n * sizeof(float));
        return ggml_add(c, ggml_add(c, x, ggml_mul(c, x, scale)), shift);
    };
    auto input = [&](int64_t n) {
        ggml_tensor* t = ggml_new_tensor_1d(c, GGML_TYPE_F32, n);
        ggml_set_input(t);
        return t;
    };

    const int64_t FD = m.flow_head_hp.flow_dim;
    g.x = input(m.flow_lm_hp.latent_dim);
    g.cond = input(m.flow_lm_hp.d_model);
    g.t_emb = input(FD);
    ggml_tensor* x = linear(fn.input_proj, fn.input_proj_b, g.x);
    ggml_tensor* y = ggml_silu(c, ggml_add(c, g.t_emb, linear(fn.cond_embed, fn.cond_embed_b, g.cond)));
    for (const auto& rb : fn.res_blocks) {
        ggml_tensor* ada = linear(rb.ada_linear, rb.ada_bias, y);
        ggml_tensor* h = ggml_norm(c, x, 1e-6f);
        if (rb.ln_w)
            h = ggml_mul(c, h, f32(rb.ln_w));
        if (rb.ln_w && rb.ln_b)
            h = ggml_add(c, h, f32(rb.ln_b));
        h = linear(rb.mlp_linear1, rb.mlp_linear1_b, modulate(h, ada));
        h = linear(rb.mlp_linear2, rb.mlp_linear2_b, ggml_silu(c, h));
        x = ggml_add(c, x, ggml_mul(c, h, ggml_view_1d(c, ada, FD, 2 * FD * sizeof(float))));
    }
    x = modulate(ggml_norm(c, x, 1e-6f), linear(fn.final_ada, fn.final_ada_b, y));
    g.out = linear(fn.final_linear, fn.final_linear_b, x);
    ggml_set_output(g.out);

    if (!copies.empty()) {
        g.buf_w = ggml_backend_alloc_ctx_tensors(g.ctx_w, be);
        if (!g.buf_w)
            return false;
        for (const auto& t : copies) {
            const std::vector<float> data = core_cpu::to_f32(t.second);
            ggml_backend_tensor_set(t.first, data.data(), 0, data.size() * sizeof(float));
        }
    }
    ggml_cgraph* gf = ggml_new_graph_custom(c, max_nodes, false);
    ggml_build_forward_expand(gf, g.out);
    g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!g.alloc || !ggml_gallocr_alloc_graph(g.alloc, gf))
        return false;
    g.gf = gf;
    g.failed = false;
    return true;
}

// flow_net_eval on the graph. False if it could not run; `flow_out` is then untouched.
static bool flow_graph_eval(pocket_tts_context* pctx, const float* cond, float s_val, float t_val, const float* x_in,
                            float* flow_out) {
    if (!flow_graph_build(pctx))
        return false;
    auto& g = pctx->flow_graph;
    auto step = std::find_if(g.timesteps.begin(), g.timesteps.end(),
                             [&](const pocket_tts_flow_graph::timestep& p) { return p.s == s_val && p.t == t_val; });
    if (step == g.timesteps.end()) {
        g.timesteps.push_back({s_val, t_val, std::vector<float>(pctx->model.flow_head_hp.flow_dim)});
        step = g.timesteps.end() - 1;
        flow_net_timesteps(pctx->model, s_val, t_val, step->emb.data());
    }
    // Inputs are uploaded every time: the allocator may reuse their memory within a run.
    ggml_backend_tensor_set(g.x, x_in, 0, ggml_nbytes(g.x));
    ggml_backend_tensor_set(g.cond, cond, 0, ggml_nbytes(g.cond));
    ggml_backend_tensor_set(g.t_emb, step->emb.data(), 0, ggml_nbytes(g.t_emb));
    if (ggml_backend_graph_compute(pctx->backend_cpu, g.gf) != GGML_STATUS_SUCCESS)
        return false;
    ggml_backend_tensor_get(g.out, flow_out, 0, ggml_nbytes(g.out));
    return true;
}

// Single evaluation of the flow network: given conditioning c, timesteps s and t,
// and current latent x, compute the flow direction. Scalar reference for flow_graph_eval.
static void flow_net_eval(pocket_tts_context* pctx, const float* cond, // (d_model,)
                          float s_val, float t_val,
                          const float* x_in, // (latent_dim,) current noise/latent
                          float* flow_out    // (latent_dim,) flow direction
) {
    const auto& m = pctx->model;
    const auto& fh = m.flow_head_hp;
    const int FD = (int)fh.flow_dim;
    const int LD = (int)m.flow_lm_hp.latent_dim;
    const int D = (int)m.flow_lm_hp.d_model;
    const auto& fn = m.flow_net;

    // 1. Input projection: x -> flow_dim
    std::vector<float> x(FD);
    linear_f32(x.data(), x_in, fn.input_proj, fn.input_proj_b, FD, LD);

    // 2. Timestep embeddings
    std::vector<float> t_combined(FD);
    flow_net_timesteps(m, s_val, t_val, t_combined.data());

    // 3. Conditioning embedding
    std::vector<float> c_emb(FD);
    linear_f32(c_emb.data(), cond, fn.cond_embed, fn.cond_embed_b, FD, D);

    // 4. Combined modulation signal: y = t_combined + c_emb
    std::vector<float> y(FD);
    vec_add(y.data(), t_combined.data(), c_emb.data(), FD);

    // Dump y for diff
    if (crispasr_env::get("CRISPASR_POCKET_DUMP_DIR")) {
        float yn = 0, tcn = 0, cn = 0;
        for (int i = 0; i < FD; i++) {
            yn += y[i] * y[i];
            tcn += t_combined[i] * t_combined[i];
            cn += c_emb[i] * c_emb[i];
        }
        fprintf(stderr, "  flow_net y_norm=%.4f t_combined_norm=%.4f c_emb_norm=%.4f\n", std::sqrt(yn), std::sqrt(tcn),
                std::sqrt(cn));
    }

    // 5. ResBlocks with AdaLN
    std::vector<float> normed(FD), ada_out(3 * FD), h_mlp(FD), h_out(FD);
    for (int r = 0; r < (int)fh.flow_depth; r++) {
        const auto& rb = fn.res_blocks[r];

        // adaLN_modulation: SiLU(y) -> Linear -> (shift, scale, gate)
        std::vector<float> y_silu(FD);
        for (int i = 0; i < FD; i++)
            y_silu[i] = silu_f(y[i]);
        linear_f32(ada_out.data(), y_silu.data(), rb.ada_linear, rb.ada_bias, 3 * FD, FD);
        float* shift = ada_out.data();
        float* scale = ada_out.data() + FD;
        float* gate = ada_out.data() + 2 * FD;

        // LayerNorm(x) * (1 + scale) + shift  (ResBlock uses eps=1e-6)
        layer_norm(normed.data(), x.data(), FD, tensor_f32_data(rb.ln_w), tensor_f32_data(rb.ln_b), 1e-6f);
        for (int i = 0; i < FD; i++)
            normed[i] = normed[i] * (1.0f + scale[i]) + shift[i];

        // MLP: Linear -> SiLU -> Linear (both with bias)
        linear_f32(h_mlp.data(), normed.data(), rb.mlp_linear1, rb.mlp_linear1_b, FD, FD);
        for (int i = 0; i < FD; i++)
            h_mlp[i] = silu_f(h_mlp[i]);
        linear_f32(h_out.data(), h_mlp.data(), rb.mlp_linear2, rb.mlp_linear2_b, FD, FD);

        // x = x + gate * h_out
        for (int i = 0; i < FD; i++)
            x[i] += gate[i] * h_out[i];

        if (crispasr_env::get("CRISPASR_POCKET_DUMP_DIR")) {
            float xn = 0, gn = 0, hn = 0;
            for (int i = 0; i < FD; i++) {
                xn += x[i] * x[i];
                gn += gate[i] * gate[i];
                hn += h_out[i] * h_out[i];
            }
            fprintf(stderr, "  flow_net ResBlock %d: x_norm=%.4f gate_norm=%.4f h_norm=%.4f\n", r, std::sqrt(xn),
                    std::sqrt(gn), std::sqrt(hn));
        }
    }

    // 6. FinalLayer: AdaLN (2-way) + linear
    std::vector<float> y_silu(FD);
    for (int i = 0; i < FD; i++)
        y_silu[i] = silu_f(y[i]);
    std::vector<float> final_ada_out(2 * FD);
    linear_f32(final_ada_out.data(), y_silu.data(), fn.final_ada, fn.final_ada_b, 2 * FD, FD);
    float* f_shift = final_ada_out.data();
    float* f_scale = final_ada_out.data() + FD;

    // LN without affine + modulate
    layer_norm(normed.data(), x.data(), FD, nullptr, nullptr, 1e-6f);

    // Dump pre-modulation x norm and post-modulation for debugging
    if (crispasr_env::get("CRISPASR_POCKET_DUMP_DIR")) {
        float x_norm = 0, normed_norm = 0;
        for (int i = 0; i < FD; i++) {
            x_norm += x[i] * x[i];
            normed_norm += normed[i] * normed[i];
        }
        fprintf(stderr, "  flow_net pre-final x_norm=%.4f normed_norm=%.4f\n", std::sqrt(x_norm),
                std::sqrt(normed_norm));
        // Dump scale/shift stats
        float scale_mean = 0, shift_mean = 0;
        for (int i = 0; i < FD; i++) {
            scale_mean += f_scale[i];
            shift_mean += f_shift[i];
        }
        fprintf(stderr, "  flow_net final scale_mean=%.4f shift_mean=%.4f\n", scale_mean / FD, shift_mean / FD);
        fprintf(stderr, "  flow_net final 1+scale first4: %.4f %.4f %.4f %.4f\n", 1.0f + f_scale[0], 1.0f + f_scale[1],
                1.0f + f_scale[2], 1.0f + f_scale[3]);
    }

    for (int i = 0; i < FD; i++)
        normed[i] = normed[i] * (1.0f + f_scale[i]) + f_shift[i];

    // Final linear: flow_dim -> latent_dim
    linear_f32(flow_out, normed.data(), fn.final_linear, fn.final_linear_b, LD, FD);
}

// LSD decode: iterative flow integration
static void flow_net_forward(pocket_tts_context* pctx, const float* backbone_out, const float* noise, int lsd_steps,
                             float* latent_out) {
    const int LD = (int)pctx->model.flow_lm_hp.latent_dim;

    // Start from noise
    std::vector<float> current(LD);
    vec_copy(current.data(), noise, LD);

    std::vector<float> flow_dir(LD);
    float dt = 1.0f / lsd_steps;
    const bool scalar = pocket_flow_scalar();
    for (int step = 0; step < lsd_steps; step++) {
        float s = (float)step / lsd_steps;
        float t = (float)(step + 1) / lsd_steps;
        if (scalar || !flow_graph_eval(pctx, backbone_out, s, t, current.data(), flow_dir.data()))
            flow_net_eval(pctx, backbone_out, s, t, current.data(), flow_dir.data());
        for (int i = 0; i < LD; i++)
            current[i] += flow_dir[i] * dt;
    }

    vec_copy(latent_out, current.data(), LD);
}

// ── EOS check ─────────────────────────────────────────────────────

static bool check_eos(pocket_tts_context* pctx, const float* backbone_out) {
    const auto& m = pctx->model;
    const int D = (int)m.flow_lm_hp.d_model;

    // Linear(d_model -> 1) + bias. The reference compares the raw linear
    // output against eos_threshold (no sigmoid).
    float logit = vec_dot(tensor_f32_data(m.out_eos_w), backbone_out, D);
    if (m.out_eos_b)
        logit += tensor_f32_data(m.out_eos_b)[0];

    return logit > pctx->params.eos_threshold;
}

// ── Mimi VAE decoder (ggml graph version) ─────────────────────────

// Helper: causal conv1d with left-only padding.
// Input x: (T, Cin), weight w: ggml (K, Cin, Cout), bias b: (Cout,) or nullptr.
// Returns (T_out, Cout) — same T for stride=1 due to causal padding.
static ggml_tensor* pocket_conv1d_causal(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int stride,
                                         int dilation = 1) {
    int K = (int)w->ne[0];
    int eff_K = (K - 1) * dilation + 1;
    int pad_left = eff_K - stride;
    if (pad_left > 0) {
        x = ggml_pad_ext(ctx, x, pad_left, 0, 0, 0, 0, 0, 0, 0);
        x = ggml_reshape_2d(ctx, x, x->ne[0], x->ne[1]);
    }
    ggml_tensor* out = ggml_conv_1d(ctx, w, x, stride, 0, dilation);
    out = ggml_reshape_2d(ctx, out, out->ne[0], out->ne[1]);
    if (b) {
        ggml_tensor* bb = ggml_reshape_2d(ctx, b, 1, ggml_nelements(b));
        out = ggml_add(ctx, out, bb);
    }
    return out;
}

// Helper: causal ConvTranspose1d — full conv then trim right to T_in * stride.
// Input x: (T, Cin), weight w: ggml (K, Cout, Cin), bias b: (Cout,) or nullptr.
// Returns (T_in * stride, Cout).
static ggml_tensor* pocket_convtr1d_causal(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b,
                                           int stride, ggml_tensor* w_perm = nullptr) {
    if (w_perm) {
        const int K = (int)w->ne[0];
        return core_convt::convt1d_decomp_tf(ctx, x, w_perm, b, stride, K, /*crop_left=*/0, /*crop_right=*/K - stride);
    }
    int T_in = (int)x->ne[0];
    int Cout = (int)w->ne[1];
    ggml_tensor* out = ggml_conv_transpose_1d(ctx, w, x, stride, 0, 1);
    int T_full = (int)out->ne[0];
    int T_want = T_in * stride;
    if (T_full > T_want) {
        // Trim from the right — keep first T_want samples
        out = ggml_view_2d(ctx, out, T_want, Cout, out->nb[1], 0);
        out = ggml_cont(ctx, out);
    }
    out = ggml_reshape_2d(ctx, out, out->ne[0], out->ne[1]);
    if (b) {
        ggml_tensor* bb = ggml_reshape_2d(ctx, b, 1, ggml_nelements(b));
        out = ggml_add(ctx, out, bb);
    }
    return out;
}

// The same for (C, T) activations on the CPU: core/cpu_conv1d_op.h, or ggml's operations between two transpositions.
static ggml_tensor* pocket_conv1d_cf(ggml_context* ctx, core_cpu_conv1d::PackedConvs& convs, ggml_tensor* x,
                                     ggml_tensor* w, ggml_tensor* b, int stride, int dilation = 1) {
    const int pad_left = ((int)w->ne[0] - 1) * dilation + 1 - stride;
    ggml_tensor* y = nullptr;
    if (stride == 1)
        y = convs.conv1d_causal(ctx, x, w, b, dilation);
    else if (dilation == 1)
        y = convs.conv1d_strided(ctx, pad_left > 0 ? ggml_pad_ext(ctx, x, 0, 0, pad_left, 0, 0, 0, 0, 0) : x, w, b,
                                 stride);
    if (y)
        return y;
    y = pocket_conv1d_causal(ctx, ggml_cont(ctx, ggml_transpose(ctx, x)), w, b, stride, dilation);
    return ggml_cont(ctx, ggml_transpose(ctx, y));
}

// Queries per block of the attention below. More than the context, so that a block's keys start in the block before.
static int pocket_mimi_block(const pocket_tts_mimi_hp& mi) {
    return (int)mi.xfmr_context + 6;
}

// Mask of one block: `block` queries, and as keys the context - 1 frames before them and the block itself.
static ggml_tensor* pocket_mimi_block_mask(ggml_context* ctx, const pocket_tts_mimi_hp& mi) {
    const int block = pocket_mimi_block(mi);
    ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, (int)mi.xfmr_context - 1 + block, block);
    ggml_set_name(mask, "block_mask");
    ggml_set_input(mask);
    return mask;
}

static void pocket_mimi_set_block_mask(ggml_tensor* mask, const pocket_tts_mimi_hp& mi) {
    std::vector<ggml_fp16_t> data((size_t)ggml_nelements(mask), ggml_fp32_to_fp16(-INFINITY));
    for (int64_t query = 0; query < mask->ne[1]; query++)
        std::fill_n(data.begin() + query * mask->ne[0] + query, mi.xfmr_context, ggml_fp32_to_fp16(0.0f));
    ggml_backend_tensor_set(mask, data.data(), 0, ggml_nbytes(mask));
}

// Attention of T frames to the last `context` ones, in blocks: with one T x T mask nearly all scores are thrown away.
// q, k, v: (head_dim, T, heads); returns (head_dim * heads, T).
static ggml_tensor* pocket_mimi_block_attention(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                                                ggml_tensor* mask, float scale) {
    const int64_t T = q->ne[1], block = mask->ne[1], before = mask->ne[0] - block;
    ggml_tensor* out = nullptr;
    for (int64_t start = 0; start < T; start += block) {
        const int64_t n = std::min(block, T - start), first = std::max<int64_t>(0, start - before);
        const int64_t keys = start + n - first, skip = before - (start - first);
        auto frames = [&](ggml_tensor* t, int64_t from, int64_t count) {
            return ggml_view_3d(ctx, t, t->ne[0], count, t->ne[2], t->nb[1], t->nb[2], from * t->nb[1]);
        };
        ggml_tensor* m = mask;
        if (n != block || skip != 0)
            m = ggml_cont(ctx, ggml_view_2d(ctx, mask, keys, n, mask->nb[1], skip * mask->nb[0]));
        ggml_tensor* a = ggml_flash_attn_ext(ctx, frames(q, start, n), frames(k, first, keys), frames(v, first, keys),
                                             m, scale, 0.0f, 0.0f);
        a = ggml_reshape_2d(ctx, a, q->ne[0] * q->ne[2], n);
        out = out ? ggml_concat(ctx, out, a, 1) : a;
    }
    return out;
}

// Transformer of the Mimi encoder or decoder: 2 layers, pre-norm LN, causal attention with limited context window,
// LayerScale, GELU FFN, RoPE. x and the result are (D, T).
// The mask is that of all frames (T, T), or of one block if `blocks`.
static ggml_tensor* build_pocket_mimi_xfmr(ggml_context* ctx, const pocket_tts_mimi_hp& mi,
                                           const std::vector<pocket_tts_transformer_layer>& layers,
                                           ggml_tensor* input_proj, ggml_tensor* output_proj, ggml_tensor* x,
                                           ggml_tensor* positions, ggml_tensor* mask, bool blocks) {
    int D = (int)mi.xfmr_d_model;
    int NH = (int)mi.xfmr_num_heads;
    int HD = D / NH;
    int T = (int)x->ne[1];

    // Apply input projection if present
    if (input_proj) {
        x = ggml_mul_mat(ctx, input_proj, x); // (D, T)
    }

    for (const auto& L : layers) {
        ggml_tensor* residual = x;

        // Pre-norm LayerNorm
        ggml_tensor* h = ggml_norm(ctx, x, 1e-5f);
        if (L.attn_norm_w)
            h = ggml_mul(ctx, h, L.attn_norm_w);
        if (L.attn_norm_b)
            h = ggml_add(ctx, h, L.attn_norm_b);

        // Fused QKV projection: (3*D, D) @ (D, T) -> (3*D, T)
        ggml_tensor* qkv = ggml_mul_mat(ctx, L.attn_in_proj, h);

        // Split Q, K, V: each (D, T)
        ggml_tensor* Q = ggml_view_2d(ctx, qkv, D, T, qkv->nb[1], 0);
        ggml_tensor* K_t = ggml_view_2d(ctx, qkv, D, T, qkv->nb[1], (size_t)D * ggml_type_size(qkv->type));
        ggml_tensor* V = ggml_view_2d(ctx, qkv, D, T, qkv->nb[1], (size_t)2 * D * ggml_type_size(qkv->type));

        // Reshape to (HD, NH, T) for RoPE
        Q = ggml_reshape_3d(ctx, ggml_cont(ctx, Q), HD, NH, T);
        K_t = ggml_reshape_3d(ctx, ggml_cont(ctx, K_t), HD, NH, T);
        V = ggml_reshape_3d(ctx, ggml_cont(ctx, V), HD, NH, T);

        // RoPE (Mimi decoder uses theta=10000)
        Q = ggml_rope_ext(ctx, Q, positions, nullptr, HD, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f,
                          0.0f);
        K_t = ggml_rope_ext(ctx, K_t, positions, nullptr, HD, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f,
                            0.0f, 0.0f);

        // Permute for flash_attn_ext: (HD, NH, T) -> (HD, T, NH)
        Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
        K_t = ggml_cont(ctx, ggml_permute(ctx, K_t, 0, 2, 1, 3));
        V = ggml_cont(ctx, ggml_permute(ctx, V, 0, 2, 1, 3));

        // Causal attention with context window mask
        float scale = 1.0f / sqrtf((float)HD);
        ggml_tensor* attn;
        if (blocks) {
            attn = pocket_mimi_block_attention(ctx, Q, K_t, V, mask, scale);
        } else {
            attn = ggml_flash_attn_ext(ctx, Q, K_t, V, mask, scale, 0.0f, 0.0f);
            attn = ggml_reshape_2d(ctx, attn, D, T); // (HD, NH, T) -> (D, T)
        }

        // Output projection
        attn = ggml_mul_mat(ctx, L.attn_out_proj, attn);

        // LayerScale
        if (L.layer_scale_1) {
            ggml_tensor* ls = ggml_reshape_2d(ctx, L.layer_scale_1, D, 1);
            attn = ggml_mul(ctx, attn, ls);
        }

        x = ggml_add(ctx, residual, attn);

        // FFN
        residual = x;
        h = ggml_norm(ctx, x, 1e-5f);
        if (L.ffn_norm_w)
            h = ggml_mul(ctx, h, L.ffn_norm_w);
        if (L.ffn_norm_b)
            h = ggml_add(ctx, h, L.ffn_norm_b);

        h = ggml_mul_mat(ctx, L.ffn_linear1, h); // (FF, T)
        h = ggml_gelu(ctx, h);
        h = ggml_mul_mat(ctx, L.ffn_linear2, h); // (D, T)

        if (L.layer_scale_2) {
            ggml_tensor* ls = ggml_reshape_2d(ctx, L.layer_scale_2, D, 1);
            h = ggml_mul(ctx, h, ls);
        }

        x = ggml_add(ctx, residual, h);
    }

    // Apply output projection if present
    if (output_proj) {
        x = ggml_mul_mat(ctx, output_proj, x); // (D, T)
    }

    return x;
}

// Build SEANet decoder graph.
// Input x: (T, Cin) where Cin = outer_dim (512), or (Cin, T) if convs are usable. Returns (T_pcm, 1) flattened.
static ggml_tensor* build_pocket_seanet_dec(ggml_context* ctx, const pocket_tts_model& m, ggml_tensor* x,
                                            core_cpu_conv1d::PackedConvs& convs) {
    const bool channels_first = convs.usable();
    auto conv = [&](ggml_tensor* t, ggml_tensor* w, ggml_tensor* b, int dilation = 1) {
        return channels_first ? pocket_conv1d_cf(ctx, convs, t, w, b, 1, dilation)
                              : pocket_conv1d_causal(ctx, t, w, b, 1, dilation);
    };
    auto elu = [&](ggml_tensor* t) { return channels_first ? core_cpu_elu::elu(ctx, t) : ggml_elu(ctx, t); };
    const auto& mi = m.mimi_hp;
    const auto& sd = m.seanet_dec;
    const auto& ratios = mi.seanet_ratios;

    // Initial conv: causal, stride=1
    if (sd.initial_conv_w) {
        x = conv(x, sd.initial_conv_w, sd.initial_conv_b);
    }

    // Stages: ELU -> ConvTranspose (upsample) -> ResBlocks
    for (size_t s = 0; s < ratios.size(); s++) {
        int ratio = ratios[s];
        const auto& stage = sd.stages[s];

        // ELU
        x = elu(x);

        // ConvTranspose1d (upsample by ratio) — causal trim
        if (stage.convtr_w) {
            if (channels_first && convs.can_transpose(stage.convtr_w, ratio)) {
                x = convs.conv_transpose_1d(ctx, x, stage.convtr_w, stage.convtr_b, ratio, 0,
                                            (int)stage.convtr_w->ne[0] - ratio);
            } else {
                if (channels_first)
                    x = ggml_cont(ctx, ggml_transpose(ctx, x));
                x = pocket_convtr1d_causal(ctx, x, stage.convtr_w, stage.convtr_b, ratio, stage.convtr_w_perm);
                if (channels_first)
                    x = ggml_cont(ctx, ggml_transpose(ctx, x));
            }
        }

        // Residual blocks
        int res_K = (int)mi.seanet_residual_kernel_size;
        for (size_t r = 0; r < stage.resblocks.size(); r++) {
            const auto& rb = stage.resblocks[r];
            if (!rb.conv0_w || !rb.conv1_w)
                continue;

            int dilation = 1;
            for (size_t d = 0; d < r; d++)
                dilation *= (int)mi.seanet_dilation_base;

            ggml_tensor* h = elu(x);

            // Dilated causal conv (Cin -> Cin/compress)
            h = conv(h, rb.conv0_w, rb.conv0_b, dilation);

            // ELU
            h = elu(h);

            // Second conv (Cin/compress -> Cin, kernel from weight)
            h = conv(h, rb.conv1_w, rb.conv1_b);

            // Residual add
            x = ggml_add(ctx, x, h);
        }
    }

    // Final: ELU -> conv (C_cur -> 1)
    x = elu(x);
    if (sd.final_conv_w) {
        x = conv(x, sd.final_conv_w, sd.final_conv_b);
    }

    // Flatten to 1D: (T_pcm, 1) -> (T_pcm,)
    x = ggml_reshape_1d(ctx, x, ggml_nelements(x));

    return x;
}

// Mimi decode using ggml compute graph (replaces manual mimi_decode).
// CPU-side: denormalize, quantizer projection, depthwise upsample.
// ggml graph: transformer + SEANet.
static void mimi_decode_ggml(pocket_tts_context* pctx, const float* latent_seq, int n_frames, float** pcm_out,
                             int* n_samples_out) {
    const auto& m = pctx->model;
    const auto& mi = m.mimi_hp;
    const int LD = (int)mi.inner_dim;           // 32
    const int OD = (int)mi.outer_dim;           // 512
    const int DS = (int)mi.downsample_stride(); // 16

    if (n_frames <= 0) {
        *pcm_out = nullptr;
        *n_samples_out = 0;
        return;
    }

    if (!m.quant_proj_w || !m.upsample_conv_w) {
        if (pctx->verbosity >= 1)
            fprintf(stderr, "pocket_tts: mimi_decode_ggml: missing tensors\n");
        *pcm_out = nullptr;
        *n_samples_out = 0;
        return;
    }

    // ── CPU-side: denormalize + quantizer projection + depthwise upsample ──

    // 1. Denormalize latents: x * emb_std + emb_mean
    std::vector<float> denorm(n_frames * LD);
    const float* std_data = tensor_f32_data(m.emb_std);
    const float* mean_data = tensor_f32_data(m.emb_mean);
    for (int f = 0; f < n_frames; f++) {
        for (int d = 0; d < LD; d++) {
            denorm[f * LD + d] = latent_seq[f * LD + d] * std_data[d] + mean_data[d];
        }
    }

    // 2. Quantizer projection: Conv1d(inner_dim -> outer_dim, kernel=1) = matmul
    std::vector<float> projected(n_frames * OD);
    const float* qp_w = tensor_f32_data(m.quant_proj_w);
    for (int f = 0; f < n_frames; f++) {
        for (int o = 0; o < OD; o++) {
            float val = 0.0f;
            for (int d = 0; d < LD; d++) {
                val += qp_w[o * LD + d] * denorm[f * LD + d];
            }
            projected[f * OD + o] = val;
        }
    }

    // 3. Depthwise upsample: ConvTranspose1d(OD, OD, K, stride=DS, groups=OD)
    int K_up = (int)m.upsample_conv_w->ne[0];
    int Cout_pg = (int)m.upsample_conv_w->ne[1];
    int T_up_full = (n_frames - 1) * DS + K_up;
    int T_up_causal = n_frames * DS;

    // Layout: (T, OD) — time-major for ggml graph input
    std::vector<float> upsampled(T_up_full * OD, 0.0f);

    if (Cout_pg == 1) {
        // Depthwise: each channel ci uses w[ci, 0, :] = data[ci * K + k]
        const float* w = tensor_f32_data(m.upsample_conv_w);
        for (int ci = 0; ci < OD; ci++) {
            for (int t = 0; t < n_frames; t++) {
                float x_val = projected[t * OD + ci]; // time-major input
                for (int k = 0; k < K_up; k++) {
                    int t_out = t * DS + k;
                    // Output in (T, OD) layout: [t_out * OD + ci]
                    upsampled[t_out * OD + ci] += w[ci * K_up + k] * x_val;
                }
            }
        }
    } else {
        // Full conv transpose — fallback (shouldn't happen for pocket-tts)
        // TODO: implement if needed
        fprintf(stderr, "pocket_tts: mimi_decode_ggml: non-depthwise upsample not implemented\n");
        *pcm_out = nullptr;
        *n_samples_out = 0;
        return;
    }

    // Add bias for upsample
    if (m.upsample_conv_b) {
        const float* bias = tensor_f32_data(m.upsample_conv_b);
        for (int t = 0; t < T_up_full; t++) {
            for (int c = 0; c < OD; c++) {
                upsampled[t * OD + c] += bias[c];
            }
        }
    }

    // Trim to causal length: keep first T_up_causal time steps
    int T_xfmr = T_up_causal;
    if (T_up_causal < T_up_full) {
        std::vector<float> trimmed(T_up_causal * OD);
        for (int t = 0; t < T_up_causal; t++) {
            memcpy(&trimmed[t * OD], &upsampled[t * OD], OD * sizeof(float));
        }
        upsampled = std::move(trimmed);
    }

    // Dump post-upsample (same as manual path for comparison)
    if (pctx->verbosity >= 2 || crispasr_env::get("CRISPASR_POCKET_DUMP_DIR")) {
        const char* dd = crispasr_env::get("CRISPASR_POCKET_DUMP_DIR");
        if (dd) {
            // Convert to channels-first for dump compatibility with manual path
            std::vector<float> dump_cf(OD * T_xfmr);
            for (int t = 0; t < T_xfmr; t++)
                for (int c = 0; c < OD; c++)
                    dump_cf[c * T_xfmr + t] = upsampled[t * OD + c];
            std::string p = std::string(dd) + "/cpp_mimi_upsample.f32";
            FILE* f = fopen(p.c_str(), "wb");
            if (f) {
                fwrite(dump_cf.data(), sizeof(float), dump_cf.size(), f);
                fclose(f);
            }
            fprintf(stderr, "POCKET_DUMP_DIR: wrote cpp_mimi_upsample.f32 (%d x %d)\n", OD, T_xfmr);
        }
    }

    // ── Build ggml graph for transformer + SEANet ──

    // Compute metadata arena size
    const size_t graph_nodes = 16384;
    const size_t buf_size = ggml_tensor_overhead() * graph_nodes + ggml_graph_overhead_custom(graph_nodes, false);
    std::vector<uint8_t> compute_meta(buf_size);

    struct ggml_init_params gp = {
        /*.mem_size   =*/compute_meta.size(),
        /*.mem_buffer =*/compute_meta.data(),
        /*.no_alloc   =*/true,
    };
    ggml_context* ctx0 = ggml_init(gp);
    if (!ctx0) {
        fprintf(stderr, "pocket_tts: mimi_decode_ggml: failed to init compute context\n");
        *pcm_out = nullptr;
        *n_samples_out = 0;
        return;
    }

    // T steps of OD features, as the transformer wants them. ggml's convolutions take (T, OD) instead.
    ggml_tensor* inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, OD, T_xfmr);
    ggml_set_name(inp, "mimi_input");
    ggml_set_input(inp);

    // Build causal mask for transformer (context-limited causal)
    int context_size = (int)mi.xfmr_context;
    const bool blocks = core_cpu_backend::is_cpu(pctx->backend);
    ggml_tensor* causal_mask;
    if (blocks) {
        causal_mask = pocket_mimi_block_mask(ctx0, mi);
    } else {
        causal_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, T_xfmr, T_xfmr);
        ggml_set_name(causal_mask, "causal_mask");
        ggml_set_input(causal_mask);
    }

    // Positions tensor for RoPE
    ggml_tensor* positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T_xfmr);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    ggml_tensor* x = build_pocket_mimi_xfmr(ctx0, mi, m.dec_transformer_layers, m.dec_xfmr_input_proj,
                                            m.dec_xfmr_output_proj, inp, positions, causal_mask, blocks);

    // Dump hook: mark post-transformer output
    const bool dump_xfmr = crispasr_env::get("CRISPASR_POCKET_DUMP_DIR") != nullptr;
    ggml_tensor* post_xfmr = nullptr;
    if (dump_xfmr || !pctx->dec_convs.usable())
        post_xfmr = ggml_cont(ctx0, ggml_transpose(ctx0, x)); // (T, OD)
    if (!pctx->dec_convs.usable())
        x = post_xfmr;
    if (dump_xfmr) {
        ggml_set_name(post_xfmr, "post_xfmr");
        ggml_set_output(post_xfmr);
    }

    x = build_pocket_seanet_dec(ctx0, m, x, pctx->dec_convs);

    ggml_set_name(x, "pcm_output");
    ggml_set_output(x);

    // Build and allocate graph
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, graph_nodes, false);
    if (dump_xfmr)
        ggml_build_forward_expand(gf, post_xfmr);
    ggml_build_forward_expand(gf, x);

    ggml_backend_sched_reset(pctx->sched);
    if (!ggml_backend_sched_alloc_graph(pctx->sched, gf)) {
        fprintf(stderr, "pocket_tts: mimi_decode_ggml: failed to alloc graph\n");
        ggml_free(ctx0);
        *pcm_out = nullptr;
        *n_samples_out = 0;
        return;
    }

    // Set input data
    ggml_tensor* inp_t = ggml_graph_get_tensor(gf, "mimi_input");
    ggml_backend_tensor_set(inp_t, upsampled.data(), 0, upsampled.size() * sizeof(float));

    // Set positions
    ggml_tensor* pos_t = ggml_graph_get_tensor(gf, "positions");
    std::vector<int32_t> pos_data(T_xfmr);
    for (int i = 0; i < T_xfmr; i++)
        pos_data[i] = i;
    ggml_backend_tensor_set(pos_t, pos_data.data(), 0, pos_data.size() * sizeof(int32_t));

    // Set causal mask (context-limited causal: 0 = attend, -inf = block)
    if (blocks) {
        pocket_mimi_set_block_mask(causal_mask, mi);
    } else {
        ggml_tensor* mask_t = ggml_graph_get_tensor(gf, "causal_mask");
        std::vector<ggml_fp16_t> mask_data((size_t)T_xfmr * T_xfmr);
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
        for (int q = 0; q < T_xfmr; q++) {
            int start = std::max(0, q - context_size + 1);
            for (int k = 0; k < T_xfmr; k++) {
                // Causal: block future (k > q) and outside context window (k < start)
                bool attend = (k <= q) && (k >= start);
                mask_data[(size_t)q * T_xfmr + k] = attend ? zero : neg_inf;
            }
        }
        ggml_backend_tensor_set(mask_t, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));
    }

    // Compute via scheduler
    ggml_status st = ggml_backend_sched_graph_compute(pctx->sched, gf);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "pocket_tts: mimi_decode_ggml: graph compute failed (status=%d)\n", (int)st);
        ggml_free(ctx0);
        *pcm_out = nullptr;
        *n_samples_out = 0;
        return;
    }

    // Dump post-transformer if requested
    if (crispasr_env::get("CRISPASR_POCKET_DUMP_DIR")) {
        ggml_tensor* pxfmr = ggml_graph_get_tensor(gf, "post_xfmr");
        if (pxfmr) {
            int n_elem = (int)ggml_nelements(pxfmr);
            std::vector<float> xfmr_data(n_elem);
            ggml_backend_tensor_get(pxfmr, xfmr_data.data(), 0, n_elem * sizeof(float));
            const char* dd = crispasr_env::get("CRISPASR_POCKET_DUMP_DIR");
            std::string p = std::string(dd) + "/cpp_mimi_post_xfmr.f32";
            FILE* f = fopen(p.c_str(), "wb");
            if (f) {
                fwrite(xfmr_data.data(), sizeof(float), xfmr_data.size(), f);
                fclose(f);
            }
            fprintf(stderr, "POCKET_DUMP_DIR: wrote cpp_mimi_post_xfmr.f32 (%d x %d)\n", T_xfmr, OD);
        }
    }

    // Read PCM output
    ggml_tensor* pcm_t = ggml_graph_get_tensor(gf, "pcm_output");
    int n_pcm = (int)ggml_nelements(pcm_t);
    *pcm_out = (float*)malloc((size_t)n_pcm * sizeof(float));
    ggml_backend_tensor_get(pcm_t, *pcm_out, 0, (size_t)n_pcm * sizeof(float));
    *n_samples_out = n_pcm;

    // Cleanup
    ggml_free(ctx0);

    if (pctx->verbosity >= 2)
        fprintf(stderr, "pocket_tts: mimi_decode_ggml: %d PCM samples\n", n_pcm);
}

// ── Mimi VAE decoder (legacy manual compute) ─────────────────────────

// Mimi decoder transformer: 2 layers with LayerScale, causal attention.
// Operates on the full sequence (non-AR batch). We reuse the same eager
// approach since sequence lengths are modest (< 2000 frames).
// Mimi transformer: shared between encoder and decoder (same architecture, different weights).
// Processes seq in-place: (T, D) with causal attention, RoPE, LayerScale, GELU FFN.
static void mimi_transformer_forward_scalar(const std::vector<pocket_tts_transformer_layer>& layers, float* seq, int T,
                                            int D, int num_heads, int dim_feedforward, int context_size) {
    const int NH = num_heads;
    const int HD = D / NH;
    const int FF = dim_feedforward;
    const int NL = (int)layers.size();

    std::vector<float> normed(D), qkv(3 * D), attn_out(D), proj_out(D);
    std::vector<float> ff_h(FF), ff_out(D), residual(D), scaled(D);

    // Per-layer KV cache: compute K,V once per position, attend from cache.
    // Reduces complexity from O(T²·D²) to O(T²·D + T·D²).
    std::vector<float> k_cache((size_t)NL * T * D);
    std::vector<float> v_cache((size_t)NL * T * D);

    for (int l = 0; l < NL; l++) {
        const auto& L = layers[l];
        float* k_layer = &k_cache[(size_t)l * T * D];
        float* v_layer = &v_cache[(size_t)l * T * D];

        for (int t = 0; t < T; t++) {
            float* x_t = &seq[t * D];

            // ─ Self-attention with pre-norm + LayerScale ─
            vec_copy(residual.data(), x_t, D);

            layer_norm(normed.data(), x_t, D, tensor_f32_data(L.attn_norm_w), tensor_f32_data(L.attn_norm_b));
            linear_f32(qkv.data(), normed.data(), L.attn_in_proj, nullptr, 3 * D, D);

            float* Q = qkv.data();
            float* K = qkv.data() + D;
            float* V = qkv.data() + 2 * D;

            // Apply RoPE to Q and K (per head)
            for (int h = 0; h < NH; h++) {
                apply_rope_inplace(&Q[h * HD], HD, t, 10000.0f);
                apply_rope_inplace(&K[h * HD], HD, t, 10000.0f);
            }

            // Store K,V in cache for this position
            vec_copy(&k_layer[t * D], K, D);
            vec_copy(&v_layer[t * D], V, D);

            // Causal attention with limited context
            int start_pos = std::max(0, t - context_size + 1);
            int att_len = t - start_pos + 1;

            vec_zero(attn_out.data(), D);
            for (int h = 0; h < NH; h++) {
                std::vector<float> scores(att_len);
                float scale = 1.0f / std::sqrt((float)HD);
                for (int p = 0; p < att_len; p++) {
                    int abs_p = start_pos + p;
                    float* Kp = &k_layer[abs_p * D];
                    scores[p] = vec_dot(&Q[h * HD], &Kp[h * HD], HD) * scale;
                }
                float max_s = *std::max_element(scores.begin(), scores.begin() + att_len);
                float sum_exp = 0.0f;
                for (int p = 0; p < att_len; p++) {
                    scores[p] = std::exp(scores[p] - max_s);
                    sum_exp += scores[p];
                }
                for (int p = 0; p < att_len; p++)
                    scores[p] /= sum_exp;

                for (int p = 0; p < att_len; p++) {
                    int abs_p = start_pos + p;
                    float* Vp = &v_layer[abs_p * D];
                    vec_fma(&attn_out[h * HD], &Vp[h * HD], scores[p], HD);
                }
            }

            linear_f32(proj_out.data(), attn_out.data(), L.attn_out_proj, nullptr, D, D);

            // LayerScale
            if (L.layer_scale_1) {
                const float* ls = tensor_f32_data(L.layer_scale_1);
                for (int i = 0; i < D; i++)
                    proj_out[i] *= ls[i];
            }

            vec_add(x_t, residual.data(), proj_out.data(), D);

            // ─ FFN with pre-norm + LayerScale ─
            vec_copy(residual.data(), x_t, D);
            layer_norm(normed.data(), x_t, D, tensor_f32_data(L.ffn_norm_w), tensor_f32_data(L.ffn_norm_b));

            linear_f32(ff_h.data(), normed.data(), L.ffn_linear1, nullptr, FF, D);
            for (int i = 0; i < FF; i++)
                ff_h[i] = gelu_f(ff_h[i]);
            linear_f32(ff_out.data(), ff_h.data(), L.ffn_linear2, nullptr, D, FF);

            // LayerScale
            if (L.layer_scale_2) {
                const float* ls = tensor_f32_data(L.layer_scale_2);
                for (int i = 0; i < D; i++)
                    ff_out[i] *= ls[i];
            }

            vec_add(x_t, residual.data(), ff_out.data(), D);
        }
    }
}

// §224 batched twin of the scalar transformer: the four linear projections
// (QKV, out-proj, FFN×2 — ~95% of the FLOPs) run as one ggml mul_mat over
// the whole sequence each; the causal limited-context attention keeps the
// scalar path's exact math. Valid because K/V at every position depend only
// on the layer INPUT (never on same-layer outputs), so precomputing them for
// all t is order-equivalent to the per-t loop.
static void mimi_transformer_forward_batched(pocket_tts_context* pctx,
                                             const std::vector<pocket_tts_transformer_layer>& layers, float* seq, int T,
                                             int D, int num_heads, int dim_feedforward, int context_size) {
    const int NH = num_heads;
    const int HD = D / NH;
    const int FF = dim_feedforward;
    const int NL = (int)layers.size();

    std::vector<float> normed_all((size_t)T * D), qkv_all((size_t)T * 3 * D);
    std::vector<float> attn_all((size_t)T * D), proj_all((size_t)T * D);
    std::vector<float> ffh_all((size_t)T * FF), ffo_all((size_t)T * D);
    std::vector<float> k_layer((size_t)T * D), v_layer((size_t)T * D);

    for (int l = 0; l < NL; l++) {
        const auto& L = layers[l];

        // 1. Pre-norm + QKV, batched over all positions
        for (int t = 0; t < T; t++)
            layer_norm(&normed_all[(size_t)t * D], &seq[(size_t)t * D], D, tensor_f32_data(L.attn_norm_w),
                       tensor_f32_data(L.attn_norm_b));
        linear_batch_ggml(pctx, qkv_all.data(), normed_all.data(), L.attn_in_proj, nullptr, T, 3 * D, D);

        // 2. RoPE on Q/K + fill the K/V caches
        for (int t = 0; t < T; t++) {
            float* Q = &qkv_all[(size_t)t * 3 * D];
            float* K = Q + D;
            float* V = Q + 2 * D;
            for (int h = 0; h < NH; h++) {
                apply_rope_inplace(&Q[h * HD], HD, t, 10000.0f);
                apply_rope_inplace(&K[h * HD], HD, t, 10000.0f);
            }
            vec_copy(&k_layer[(size_t)t * D], K, D);
            vec_copy(&v_layer[(size_t)t * D], V, D);
        }

        // 3. Causal attention with limited context (identical to scalar path)
        for (int t = 0; t < T; t++) {
            const float* Q = &qkv_all[(size_t)t * 3 * D];
            float* attn_out = &attn_all[(size_t)t * D];
            vec_zero(attn_out, D);
            int start_pos = std::max(0, t - context_size + 1);
            int att_len = t - start_pos + 1;
            for (int h = 0; h < NH; h++) {
                std::vector<float> scores(att_len);
                float scale = 1.0f / std::sqrt((float)HD);
                for (int p = 0; p < att_len; p++)
                    scores[p] = vec_dot(&Q[h * HD], &k_layer[(size_t)(start_pos + p) * D + h * HD], HD) * scale;
                float max_s = *std::max_element(scores.begin(), scores.end());
                float sum_exp = 0.0f;
                for (int p = 0; p < att_len; p++) {
                    scores[p] = std::exp(scores[p] - max_s);
                    sum_exp += scores[p];
                }
                for (int p = 0; p < att_len; p++)
                    scores[p] /= sum_exp;
                for (int p = 0; p < att_len; p++)
                    vec_fma(&attn_out[h * HD], &v_layer[(size_t)(start_pos + p) * D + h * HD], scores[p], HD);
            }
        }

        // 4. Out-proj (batched) + LayerScale + residual
        linear_batch_ggml(pctx, proj_all.data(), attn_all.data(), L.attn_out_proj, nullptr, T, D, D);
        const float* ls1 = L.layer_scale_1 ? tensor_f32_data(L.layer_scale_1) : nullptr;
        for (int t = 0; t < T; t++)
            for (int i = 0; i < D; i++)
                seq[(size_t)t * D + i] += ls1 ? proj_all[(size_t)t * D + i] * ls1[i] : proj_all[(size_t)t * D + i];

        // 5. FFN, batched
        for (int t = 0; t < T; t++)
            layer_norm(&normed_all[(size_t)t * D], &seq[(size_t)t * D], D, tensor_f32_data(L.ffn_norm_w),
                       tensor_f32_data(L.ffn_norm_b));
        linear_batch_ggml(pctx, ffh_all.data(), normed_all.data(), L.ffn_linear1, nullptr, T, FF, D);
        for (size_t i = 0; i < (size_t)T * FF; i++)
            ffh_all[i] = gelu_f(ffh_all[i]);
        linear_batch_ggml(pctx, ffo_all.data(), ffh_all.data(), L.ffn_linear2, nullptr, T, D, FF);
        const float* ls2 = L.layer_scale_2 ? tensor_f32_data(L.layer_scale_2) : nullptr;
        for (int t = 0; t < T; t++)
            for (int i = 0; i < D; i++)
                seq[(size_t)t * D + i] += ls2 ? ffo_all[(size_t)t * D + i] * ls2[i] : ffo_all[(size_t)t * D + i];
    }
}

static void mimi_transformer_forward(pocket_tts_context* pctx, const std::vector<pocket_tts_transformer_layer>& layers,
                                     float* seq, int T, int D, int num_heads, int dim_feedforward, int context_size) {
    if (pocket_mimi_scalar())
        mimi_transformer_forward_scalar(layers, seq, T, D, num_heads, dim_feedforward, context_size);
    else
        mimi_transformer_forward_batched(pctx, layers, seq, T, D, num_heads, dim_feedforward, context_size);
}

// ELU activation
static inline float elu_f(float x, float alpha = 1.0f) {
    return x >= 0.0f ? x : alpha * (std::exp(x) - 1.0f);
}

// Conv1d (naive, valid padding handled by caller with explicit padding)
// w: (Cout, Cin, K), b: (Cout,) or nullptr
// Input: (Cin, T_in), Output: (Cout, T_out) where T_out depends on stride/pad
static void conv1d_eager(float* out, const float* in, int Cin, int T_in, ggml_tensor* w_tensor, ggml_tensor* b_tensor,
                         int stride, int pad_left, int pad_right) {
    const float* w = tensor_f32_data(w_tensor);
    const int K = (int)w_tensor->ne[0];
    const int Cin_w = (int)w_tensor->ne[1];
    const int Cout = (int)w_tensor->ne[2];
    (void)Cin_w; // should equal Cin

    int T_padded = T_in + pad_left + pad_right;
    int T_out = (T_padded - K) / stride + 1;

    for (int co = 0; co < Cout; co++) {
        float bias_val = b_tensor ? tensor_f32_data(b_tensor)[co] : 0.0f;
        for (int t = 0; t < T_out; t++) {
            float val = bias_val;
            int t_start = t * stride - pad_left;
            for (int ci = 0; ci < Cin; ci++) {
                for (int k = 0; k < K; k++) {
                    int t_in = t_start + k;
                    if (t_in >= 0 && t_in < T_in) {
                        val += w[(co * Cin + ci) * K + k] * in[ci * T_in + t_in];
                    }
                }
            }
            out[co * T_out + t] = val;
        }
    }
}

// §224: ggml-graph twin of conv1d_eager — identical layout contract
// (channels-first (Cin,T) flat = ggml ne (T, Cin); weight ne (K, Cin, Cout)
// is exactly ggml_conv_1d's kernel layout). Threaded im2col+matmul instead
// of scalar loops; the SEANet voice-conditioning encoder alone was 27 s of
// scalar convs on a 16.5 s reference.
static void conv1d_ggml(pocket_tts_context* pctx, float* out, const float* in, int Cin, int T_in, ggml_tensor* w_tensor,
                        ggml_tensor* b_tensor, int stride, int pad_left, int pad_right) {
    if (pocket_mimi_scalar()) {
        conv1d_eager(out, in, Cin, T_in, w_tensor, b_tensor, stride, pad_left, pad_right);
        return;
    }
    ggml_backend_t be = pocket_cpu_backend(pctx);
    const int K = (int)w_tensor->ne[0];
    const int Cout = (int)w_tensor->ne[2];
    const int T_out = (T_in + pad_left + pad_right - K) / stride + 1;

    size_t mem = ggml_tensor_overhead() * 14 + ggml_graph_overhead();
    struct ggml_init_params gp = {mem, nullptr, true};
    ggml_context* c0 = ggml_init(gp);
    ggml_tensor* inp = ggml_new_tensor_2d(c0, GGML_TYPE_F32, T_in, Cin);
    ggml_set_input(inp);
    ggml_tensor* x = (pad_left || pad_right) ? ggml_pad_ext(c0, inp, pad_left, pad_right, 0, 0, 0, 0, 0, 0) : inp;
    ggml_tensor* cur = ggml_conv_1d(c0, w_tensor, x, stride, 0, 1); // (T_out, Cout)
    if (b_tensor) {
        ggml_tensor* b = b_tensor->type == GGML_TYPE_F32 ? b_tensor : ggml_cast(c0, b_tensor, GGML_TYPE_F32);
        cur = ggml_add(c0, cur, ggml_reshape_2d(c0, b, 1, Cout));
    }
    ggml_set_output(cur);
    ggml_cgraph* gf = ggml_new_graph(c0);
    ggml_build_forward_expand(gf, cur);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    bool ok = false;
    if (ggml_gallocr_alloc_graph(ga, gf)) {
        ggml_backend_tensor_set(inp, in, 0, (size_t)Cin * T_in * sizeof(float));
        if (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS) {
            // (T_out, Cout) flat == channels-first (Cout, T_out) — direct copy
            ggml_backend_tensor_get(cur, out, 0, (size_t)Cout * T_out * sizeof(float));
            ok = true;
        }
    }
    ggml_gallocr_free(ga);
    ggml_free(c0);
    if (!ok)
        conv1d_eager(out, in, Cin, T_in, w_tensor, b_tensor, stride, pad_left, pad_right);
}

// ConvTranspose1d (naive)
// GGUF ne = [K, Cout, Cin]: ggml row-major data[cin * Cout * K + cout * K + k].
// PyTorch ConvTranspose1d weight is (Cin, Cout, K).
// Input: (Cin, T_in) -> Output: (Cout, T_out) where T_out = (T_in-1)*stride + K - 2*pad
static void conv_transpose1d_eager(float* out, const float* in, int Cin, int T_in, ggml_tensor* w_tensor,
                                   ggml_tensor* b_tensor, int stride, int pad) {
    const float* w = tensor_f32_data(w_tensor);
    const int K = (int)w_tensor->ne[0];
    const int Cout = (int)w_tensor->ne[1];
    const int Cin_w = (int)w_tensor->ne[2];
    (void)Cin_w;

    int T_out = (T_in - 1) * stride + K;
    int T_out_cropped = T_out - 2 * pad;

    // Zero output
    memset(out, 0, (size_t)Cout * T_out_cropped * sizeof(float));

    // Accumulate: for each input position and kernel tap
    for (int ci = 0; ci < Cin; ci++) {
        for (int t = 0; t < T_in; t++) {
            float x_val = in[ci * T_in + t];
            for (int k = 0; k < K; k++) {
                int t_out_raw = t * stride + k;
                int t_out_pos = t_out_raw - pad;
                if (t_out_pos >= 0 && t_out_pos < T_out_cropped) {
                    for (int co = 0; co < Cout; co++) {
                        // ggml row-major: data[cin * Cout * K + cout * K + k]
                        out[co * T_out_cropped + t_out_pos] += w[ci * Cout * K + co * K + k] * x_val;
                    }
                }
            }
        }
    }

    // Add bias
    if (b_tensor) {
        const float* b = tensor_f32_data(b_tensor);
        for (int co = 0; co < Cout; co++) {
            for (int t = 0; t < T_out_cropped; t++) {
                out[co * T_out_cropped + t] += b[co];
            }
        }
    }
}

// Mimi VAE decoder: latent sequence -> 24 kHz PCM
static void mimi_decode(pocket_tts_context* pctx, const float* latent_seq, int n_frames, float** pcm_out,
                        int* n_samples_out) {
    const auto& m = pctx->model;
    const auto& mi = m.mimi_hp;
    const int LD = (int)mi.inner_dim;           // 32
    const int OD = (int)mi.outer_dim;           // 512
    const int DS = (int)mi.downsample_stride(); // 16

    if (n_frames <= 0) {
        *pcm_out = nullptr;
        *n_samples_out = 0;
        return;
    }

    // Verify essential tensors are loaded
    if (!m.quant_proj_w || !m.upsample_conv_w) {
        if (pctx->verbosity >= 1)
            fprintf(stderr, "pocket_tts: mimi_decode: missing tensors (quant_proj=%p, upsample=%p)\n",
                    (void*)m.quant_proj_w, (void*)m.upsample_conv_w);
        *pcm_out = nullptr;
        *n_samples_out = 0;
        return;
    }

    // 1. Denormalize latents: x * emb_std + emb_mean
    std::vector<float> denorm(n_frames * LD);
    const float* std_data = tensor_f32_data(m.emb_std);
    const float* mean_data = tensor_f32_data(m.emb_mean);
    for (int f = 0; f < n_frames; f++) {
        for (int d = 0; d < LD; d++) {
            denorm[f * LD + d] = latent_seq[f * LD + d] * std_data[d] + mean_data[d];
        }
    }

    // 2. Quantizer projection: Conv1d(inner_dim -> outer_dim, kernel=1)
    // quant_proj_w: Conv1d(inner_dim -> outer_dim, K=1), stored in GGUF as
    // ne=[1, 32, 512] — ggml row-major: data[cout * Cin + cin], i.e. (Cout, Cin).
    std::vector<float> projected(n_frames * OD);
    const float* qp_w = tensor_f32_data(m.quant_proj_w);
    for (int f = 0; f < n_frames; f++) {
        for (int o = 0; o < OD; o++) {
            float val = 0.0f;
            for (int d = 0; d < LD; d++) {
                val += qp_w[o * LD + d] * denorm[f * LD + d];
            }
            projected[f * OD + o] = val;
        }
    }

    // 3. Upsample: ConvTranspose1d(outer_dim -> outer_dim, stride=DS)
    // Input layout: channels-first (OD, n_frames) — transpose projected
    std::vector<float> channels_first(n_frames * OD);
    for (int f = 0; f < n_frames; f++) {
        for (int c = 0; c < OD; c++) {
            channels_first[c * n_frames + f] = projected[f * OD + c];
        }
    }

    // Upsample: depthwise ConvTranspose1d (groups=Cin=512), causal.
    // Full convtr (no padding), then trim right by K-S to get T*S output.
    int K_up = (int)m.upsample_conv_w->ne[0];
    int Cout_pg = (int)m.upsample_conv_w->ne[1]; // 1 (per-group output channels)
    int T_up_full = (n_frames - 1) * DS + K_up;  // full transposed conv length
    int T_up_causal = n_frames * DS;             // causal: keep first T*S samples
    std::vector<float> upsampled(OD * T_up_full, 0.0f);

    if (Cout_pg == 1) {
        // Depthwise: each channel ci uses w[ci, 0, :] (= data[ci * K + k])
        const float* w = tensor_f32_data(m.upsample_conv_w);
        for (int ci = 0; ci < OD; ci++) {
            for (int t = 0; t < n_frames; t++) {
                float x_val = channels_first[ci * n_frames + t];
                for (int k = 0; k < K_up; k++) {
                    int t_out = t * DS + k; // no padding offset
                    upsampled[ci * T_up_full + t_out] += w[ci * K_up + k] * x_val;
                }
            }
        }
    } else {
        conv_transpose1d_eager(upsampled.data(), channels_first.data(), OD, n_frames, m.upsample_conv_w,
                               m.upsample_conv_b, DS, 0);
    }
    // Trim to causal length: keep first T*S samples per channel
    if (T_up_causal < T_up_full) {
        std::vector<float> trimmed(OD * T_up_causal);
        for (int c = 0; c < OD; c++)
            memcpy(&trimmed[c * T_up_causal], &upsampled[c * T_up_full], T_up_causal * sizeof(float));
        upsampled = std::move(trimmed);
    }
    int T_xfmr = T_up_causal;

    // Dump post-upsample
    if (pctx->verbosity >= 2 || crispasr_env::get("CRISPASR_POCKET_DUMP_DIR")) {
        const char* dd = crispasr_env::get("CRISPASR_POCKET_DUMP_DIR");
        if (dd) {
            std::string p = std::string(dd) + "/cpp_mimi_upsample.f32";
            FILE* f = fopen(p.c_str(), "wb");
            if (f) {
                fwrite(upsampled.data(), sizeof(float), upsampled.size(), f);
                fclose(f);
            }
            fprintf(stderr, "POCKET_DUMP_DIR: wrote cpp_mimi_upsample.f32 (%d x %d)\n", OD, T_xfmr);
        }
    }

    // 4. Decoder transformer (2 layers, 512D, context=250, LayerScale)
    // Convert to seq-first layout: (T, D)
    std::vector<float> xfmr_seq(T_xfmr * OD);
    for (int t = 0; t < T_xfmr; t++) {
        for (int c = 0; c < OD; c++) {
            xfmr_seq[t * OD + c] = upsampled[c * T_xfmr + t];
        }
    }

    // Apply input projection if present
    if (m.dec_xfmr_input_proj) {
        std::vector<float> proj_seq(T_xfmr * OD);
        for (int t = 0; t < T_xfmr; t++) {
            linear_f32(&proj_seq[t * OD], &xfmr_seq[t * OD], m.dec_xfmr_input_proj, nullptr, OD, OD);
        }
        xfmr_seq = std::move(proj_seq);
    }

    mimi_transformer_forward(pctx, m.dec_transformer_layers, xfmr_seq.data(), T_xfmr, OD, (int)mi.xfmr_num_heads,
                             (int)mi.xfmr_dim_feedforward, (int)mi.xfmr_context);

    // Apply output projection if present
    if (m.dec_xfmr_output_proj) {
        std::vector<float> proj_seq(T_xfmr * OD);
        for (int t = 0; t < T_xfmr; t++) {
            linear_f32(&proj_seq[t * OD], &xfmr_seq[t * OD], m.dec_xfmr_output_proj, nullptr, OD, OD);
        }
        xfmr_seq = std::move(proj_seq);
    }

    // Dump post-transformer
    if (crispasr_env::get("CRISPASR_POCKET_DUMP_DIR")) {
        const char* dd = crispasr_env::get("CRISPASR_POCKET_DUMP_DIR");
        std::string p = std::string(dd) + "/cpp_mimi_post_xfmr.f32";
        FILE* f = fopen(p.c_str(), "wb");
        if (f) {
            fwrite(xfmr_seq.data(), sizeof(float), xfmr_seq.size(), f);
            fclose(f);
        }
        fprintf(stderr, "POCKET_DUMP_DIR: wrote cpp_mimi_post_xfmr.f32 (%d x %d)\n", T_xfmr, OD);
    }

    // Convert back to channels-first: (OD, T_xfmr)
    std::vector<float> dec_in(OD * T_xfmr);
    for (int t = 0; t < T_xfmr; t++) {
        for (int c = 0; c < OD; c++) {
            dec_in[c * T_xfmr + t] = xfmr_seq[t * OD + c];
        }
    }

    // 5. SEANet decoder
    const auto& sd = m.seanet_dec;
    const auto& ratios = mi.seanet_ratios;
    int n_filters = (int)mi.seanet_n_filters;
    int mult = 1;
    for (int r : ratios)
        (void)r, mult *= 2; // mult = 2^n_ratios at start for initial conv
    // Actually: initial conv maps from seanet_dimension -> mult*n_filters
    // where mult = 2^(n_ratios) for the first stage, halving each time.

    // Initial conv: (seanet_dimension -> mult*n_filters, kernel=seanet_kernel_size)
    int seanet_K = (int)mi.seanet_kernel_size;
    int T_cur = T_xfmr;
    int C_cur = OD;

    // Compute initial mult
    mult = 1;
    for (size_t i = 0; i < ratios.size(); i++)
        mult *= 2;
    int C_init = mult * n_filters; // e.g., 8 * 64 = 512 for 3 ratios

    // Initial conv with causal padding (left-only, matching SEANet streaming convention)
    int pad_init_left = seanet_K - 1; // effective_kernel - stride, stride=1
    std::vector<float> seanet_buf(C_init * T_cur);
    if (sd.initial_conv_w) {
        conv1d_ggml(pctx, seanet_buf.data(), dec_in.data(), C_cur, T_cur, sd.initial_conv_w, sd.initial_conv_b, 1,
                    pad_init_left, 0);
        C_cur = C_init;
    } else {
        seanet_buf = dec_in;
    }

    // Stages: ELU -> ConvTranspose (upsample) -> ResBlocks
    for (size_t s = 0; s < ratios.size(); s++) {
        int ratio = ratios[s];
        mult /= 2;
        int C_out = mult * n_filters;
        const auto& stage = sd.stages[s];

        // ELU activation
        for (int i = 0; i < C_cur * T_cur; i++)
            seanet_buf[i] = elu_f(seanet_buf[i]);

        // ConvTranspose1d (upsample by ratio) — causal: no padding, trim right by K-S
        if (stage.convtr_w) {
            int K_tr = (int)stage.convtr_w->ne[0];
            int T_full = (T_cur - 1) * ratio + K_tr; // full transposed conv output
            int T_new = T_cur * ratio;               // causal: keep first T*S samples
            std::vector<float> up_buf(C_out * T_full);
            conv_transpose1d_eager(up_buf.data(), seanet_buf.data(), C_cur, T_cur, stage.convtr_w, stage.convtr_b,
                                   ratio, 0); // pad=0
            // Trim right by (K_tr - ratio) to get causal output
            if (T_new < T_full) {
                std::vector<float> trimmed(C_out * T_new);
                for (int c = 0; c < C_out; c++)
                    memcpy(&trimmed[c * T_new], &up_buf[c * T_full], T_new * sizeof(float));
                seanet_buf = std::move(trimmed);
            } else {
                seanet_buf = std::move(up_buf);
            }
            T_cur = T_new;
            C_cur = C_out;
        }

        // Residual blocks
        int res_K = (int)mi.seanet_residual_kernel_size;
        for (size_t r = 0; r < stage.resblocks.size(); r++) {
            const auto& rb = stage.resblocks[r];
            int C_hidden = C_cur / (int)mi.seanet_compress;
            int dilation = 1;
            for (uint32_t d = 0; d < r; d++)
                dilation *= (int)mi.seanet_dilation_base;

            if (rb.conv0_w && rb.conv1_w) {
                // ELU -> dilated conv -> ELU -> conv1x1
                std::vector<float> h(C_hidden * T_cur);
                // First: ELU on input
                std::vector<float> act_buf(C_cur * T_cur);
                for (int i = 0; i < C_cur * T_cur; i++)
                    act_buf[i] = elu_f(seanet_buf[i]);

                // Dilated conv — causal: pad_left = (K-1)*dilation, pad_right = 0
                int eff_K = (res_K - 1) * dilation + 1; // effective kernel size
                int pad_d_left = eff_K - 1;             // causal left padding
                conv1d_ggml(pctx, h.data(), act_buf.data(), C_cur, T_cur, rb.conv0_w, rb.conv0_b, 1, pad_d_left, 0);
                int C_h = (int)rb.conv0_w->ne[2];

                // ELU
                for (int i = 0; i < C_h * T_cur; i++)
                    h[i] = elu_f(h[i]);

                // Second conv — causal: pad_left = K-1, pad_right = 0
                int K1 = (int)rb.conv1_w->ne[0];
                int pad1_left = K1 - 1;
                std::vector<float> h2(C_cur * T_cur);
                conv1d_ggml(pctx, h2.data(), h.data(), C_h, T_cur, rb.conv1_w, rb.conv1_b, 1, pad1_left, 0);

                // Residual add
                for (int i = 0; i < C_cur * T_cur; i++)
                    seanet_buf[i] += h2[i];
            }
        }
    }

    // Final: ELU -> conv (C_cur -> 1, kernel=last_kernel_size)
    for (int i = 0; i < C_cur * T_cur; i++)
        seanet_buf[i] = elu_f(seanet_buf[i]);

    int last_K = (int)mi.seanet_last_kernel_size;
    int pad_last_left = last_K - 1; // causal
    int n_out_samples = T_cur;      // causal pad preserves length
    std::vector<float> pcm_buf(n_out_samples);
    if (sd.final_conv_w) {
        conv1d_ggml(pctx, pcm_buf.data(), seanet_buf.data(), C_cur, T_cur, sd.final_conv_w, sd.final_conv_b, 1,
                    pad_last_left, 0);
    }

    // Allocate output
    *n_samples_out = n_out_samples;
    *pcm_out = (float*)malloc((size_t)n_out_samples * sizeof(float));
    memcpy(*pcm_out, pcm_buf.data(), (size_t)n_out_samples * sizeof(float));
}

// CRISPASR_POCKET_MIMI_DUMP=<path>: dump the (deterministic) conditioning latents for scalar-vs-graph A/B — the sampler
// is stochastic, so WAV comparison cannot validate the encoder.
static void pocket_mimi_dump(const float* latents, size_t n) {
    if (const char* path = crispasr_env::get("CRISPASR_POCKET_MIMI_DUMP")) {
        if (FILE* f = fopen(path, "wb")) {
            fwrite(latents, sizeof(float), n, f);
            fclose(f);
        }
    }
}

// The Mimi encoder as one graph on the CPU, (C, T) throughout: SEANet, transformer, downsampling. Its comments are in
// mimi_encode(), the same computation in loops.
static void mimi_encode_ggml(pocket_tts_context* pctx, const float* pcm, int n_samples, float** latent_out,
                             int* n_frames_out) {
    const auto& m = pctx->model;
    const auto& mi = m.mimi_hp;
    const auto& se = m.seanet_enc;
    auto& convs = pctx->enc_convs;
    pocket_tts_bench_stage bench("mimi_encode");

    const int latent_hop = (int)mi.hop_length() * (int)mi.downsample_stride();
    const int n_padded = (n_samples + latent_hop - 1) / latent_hop * latent_hop;
    const int T = n_padded / (int)mi.hop_length();

    const size_t graph_nodes = 1024 + 64 * (size_t)(T / pocket_mimi_block(mi) + 1);
    ggml_init_params gp = {ggml_tensor_overhead() * graph_nodes + ggml_graph_overhead_custom(graph_nodes, false),
                           nullptr, true};
    ggml_context* ctx0 = ggml_init(gp);
    if (!ctx0)
        return;
    ggml_tensor* inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_padded);
    ggml_set_input(inp);
    ggml_tensor* positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    ggml_set_input(positions);
    ggml_tensor* mask = pocket_mimi_block_mask(ctx0, mi);

    ggml_tensor* x = pocket_conv1d_cf(ctx0, convs, inp, se.initial_conv_w, se.initial_conv_b, 1);
    for (size_t s = 0; s < se.stages.size(); s++) {
        const auto& stage = se.stages[s];
        int dilation = 1;
        for (const auto& rb : stage.resblocks) {
            if (rb.conv0_w && rb.conv1_w) {
                ggml_tensor* h =
                    pocket_conv1d_cf(ctx0, convs, core_cpu_elu::elu(ctx0, x), rb.conv0_w, rb.conv0_b, 1, dilation);
                h = pocket_conv1d_cf(ctx0, convs, core_cpu_elu::elu(ctx0, h), rb.conv1_w, rb.conv1_b, 1);
                x = ggml_add(ctx0, x, h);
            }
            dilation *= (int)mi.seanet_dilation_base;
        }
        x = core_cpu_elu::elu(ctx0, x);
        if (stage.conv_w) // the ratios of the decoder in reverse
            x = pocket_conv1d_cf(ctx0, convs, x, stage.conv_w, stage.conv_b,
                                 (int)mi.seanet_ratios[mi.seanet_ratios.size() - 1 - s]);
    }
    x = core_cpu_elu::elu(ctx0, x);
    if (se.final_conv_w)
        x = pocket_conv1d_cf(ctx0, convs, x, se.final_conv_w, se.final_conv_b, 1);

    x = build_pocket_mimi_xfmr(ctx0, mi, m.enc_transformer_layers, m.enc_xfmr_input_proj, m.enc_xfmr_output_proj, x,
                               positions, mask, /*blocks=*/true);

    if (m.downsample_conv_w) {
        // The first frame repeated in front, not zeros: a convolution without padding of its own.
        const int DS = (int)mi.downsample_stride(), pad = (int)m.downsample_conv_w->ne[0] - DS;
        if (pad > 0)
            x = ggml_concat(
                ctx0, ggml_repeat_4d(ctx0, ggml_view_2d(ctx0, x, x->ne[0], 1, x->nb[1], 0), x->ne[0], pad, 1, 1), x, 1);
        ggml_tensor* y = convs.conv1d_strided(ctx0, x, m.downsample_conv_w, m.downsample_conv_b, DS);
        if (!y) {
            y = ggml_conv_1d(ctx0, m.downsample_conv_w, ggml_cont(ctx0, ggml_transpose(ctx0, x)), DS, 0, 1);
            y = ggml_cont(ctx0, ggml_transpose(ctx0, y));
            if (m.downsample_conv_b)
                y = ggml_add(ctx0, y, m.downsample_conv_b);
        }
        x = y; // (LD, frames)
        ggml_set_output(x);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx0, graph_nodes, false);
        ggml_build_forward_expand(gf, x);
        ggml_backend_t backend = pocket_cpu_backend(pctx);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        bool ok = ggml_gallocr_alloc_graph(ga, gf);
        if (ok) {
            std::vector<float> padded((size_t)n_padded, 0.0f);
            std::copy(pcm, pcm + n_samples, padded.begin());
            ggml_backend_tensor_set(inp, padded.data(), 0, ggml_nbytes(inp));
            std::vector<int32_t> pos((size_t)T);
            std::iota(pos.begin(), pos.end(), 0);
            ggml_backend_tensor_set(positions, pos.data(), 0, ggml_nbytes(positions));
            pocket_mimi_set_block_mask(mask, mi);
            ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok && (*latent_out = (float*)malloc(ggml_nbytes(x)))) {
            *n_frames_out = (int)x->ne[1];
            ggml_backend_tensor_get(x, *latent_out, 0, ggml_nbytes(x));
            pocket_mimi_dump(*latent_out, (size_t)ggml_nelements(x));
            if (pctx->verbosity >= 1)
                fprintf(stderr, "pocket_tts: mimi encode: %d samples → %d latent frames\n", n_samples, *n_frames_out);
        } else {
            fprintf(stderr, "pocket_tts: mimi encode failed\n");
        }
        ggml_gallocr_free(ga);
    }
    ggml_free(ctx0);
}

// Mimi VAE encoder: 24 kHz PCM -> continuous latents (voice cloning only)
// Mimi VAE encoder: 24 kHz PCM -> continuous 32-dim latents (for voice cloning)
// Pipeline: pad → SEANet encoder → encoder transformer → downsample → latents
static void mimi_encode(pocket_tts_context* pctx, const float* pcm, int n_samples, float** latent_out,
                        int* n_frames_out) {
    const auto& m = pctx->model;
    const auto& mi = m.mimi_hp;
    const auto& se = m.seanet_enc;
    const int OD = (int)mi.outer_dim; // 512
    const int LD = (int)mi.inner_dim; // 32

    *latent_out = nullptr;
    *n_frames_out = 0;

    if (!m.has_voice_cloning || !se.initial_conv_w) {
        fprintf(stderr, "pocket_tts: mimi_encode requires voice-cloning encoder weights\n");
        return;
    }

    if (!pocket_mimi_scalar()) {
        mimi_encode_ggml(pctx, pcm, n_samples, latent_out, n_frames_out);
        return;
    }

    // 1. Pad PCM up to a whole LATENT frame, not just a hop.
    // The encoder maps samples -> hop-length STFT frames -> a further /downsample_stride
    // conv to reach the 12.5 Hz latent rate. Padding only to a hop multiple can leave the
    // downsample one short (floor), giving one fewer latent frame than the reference model,
    // which ceils. A missing voice frame shifts every downstream RoPE position by one and
    // corrupts the very first generated latent, which the Mimi decoder renders as an onset
    // "gong". Pad to a full latent frame (hop * downsample_stride samples) so the encoded
    // frame count matches the reference.
    int hop = (int)mi.hop_length();                     // 120
    int latent_hop = hop * (int)mi.downsample_stride(); // 120 * 16 = 1920
    int n_padded = ((n_samples + latent_hop - 1) / latent_hop) * latent_hop;
    std::vector<float> pcm_padded(n_padded, 0.0f);
    memcpy(pcm_padded.data(), pcm, n_samples * sizeof(float));

    const auto _t_enc0 = std::chrono::steady_clock::now();
    auto bench_mark = [&](const char* what) {
        if (!pocket_tts_bench_enabled())
            return;
        static thread_local std::chrono::steady_clock::time_point prev;
        auto now = std::chrono::steady_clock::now();
        auto from = (what[0] == 's') ? _t_enc0 : prev; // "seanet" measures from start
        fprintf(stderr, "  pocket_tts_bench: mimi_enc_%-13s %.2f ms\n", what,
                std::chrono::duration<double, std::milli>(now - from).count());
        prev = now;
    };

    // 2. SEANet encoder (all convolutions are causal)
    int T_cur = n_padded;
    int C_cur = 1; // mono PCM

    // Encoder ratios are reversed from decoder: [4, 5, 6]
    std::vector<int> enc_ratios(mi.seanet_ratios.rbegin(), mi.seanet_ratios.rend());
    int n_filters = (int)mi.seanet_n_filters;        // 64
    int seanet_K = (int)mi.seanet_kernel_size;       // 7
    int res_K = (int)mi.seanet_residual_kernel_size; // 3
    uint32_t n_res = mi.seanet_n_residual_layers;    // 1

    // Initial conv: (1 -> n_filters, kernel=7, causal)
    int pad_init = seanet_K - 1; // causal left padding
    int C_init = n_filters;
    std::vector<float> enc_buf(C_init * T_cur);

    // Input is single-channel: (1, T_cur)
    conv1d_ggml(pctx, enc_buf.data(), pcm_padded.data(), C_cur, T_cur, se.initial_conv_w, se.initial_conv_b, 1,
                pad_init, 0);
    C_cur = C_init;

    // Encoder stages: {ResBlock → ELU → stride_conv} × n_stages
    int mult = 1;
    for (size_t s = 0; s < enc_ratios.size(); s++) {
        int ratio = enc_ratios[s];
        const auto& stage = se.stages[s];

        // Residual blocks
        for (size_t r = 0; r < stage.resblocks.size(); r++) {
            const auto& rb = stage.resblocks[r];
            int dilation = 1;
            for (uint32_t d = 0; d < r; d++)
                dilation *= (int)mi.seanet_dilation_base;

            if (rb.conv0_w && rb.conv1_w) {
                int C_hidden = C_cur / (int)mi.seanet_compress;
                // ELU → dilated conv → ELU → conv1 + residual
                std::vector<float> act_buf(C_cur * T_cur);
                for (int i = 0; i < C_cur * T_cur; i++)
                    act_buf[i] = elu_f(enc_buf[i]);

                int eff_K = (res_K - 1) * dilation + 1;
                int pad_d = eff_K - 1; // causal
                std::vector<float> h(C_hidden * T_cur);
                conv1d_ggml(pctx, h.data(), act_buf.data(), C_cur, T_cur, rb.conv0_w, rb.conv0_b, 1, pad_d, 0);
                int C_h = (int)rb.conv0_w->ne[2];

                for (int i = 0; i < C_h * T_cur; i++)
                    h[i] = elu_f(h[i]);

                int K1 = (int)rb.conv1_w->ne[0];
                int pad1 = K1 - 1; // causal
                std::vector<float> h2(C_cur * T_cur);
                conv1d_ggml(pctx, h2.data(), h.data(), C_h, T_cur, rb.conv1_w, rb.conv1_b, 1, pad1, 0);

                // Residual add
                for (int i = 0; i < C_cur * T_cur; i++)
                    enc_buf[i] += h2[i];
            }
        }

        // ELU
        for (int i = 0; i < C_cur * T_cur; i++)
            enc_buf[i] = elu_f(enc_buf[i]);

        // Stride conv (downsample): causal padding
        if (stage.conv_w) {
            mult += 1;
            int C_out = n_filters * (1 << (s + 1)); // 128, 256, 512
            int K_s = (int)stage.conv_w->ne[0];
            int pad_s = K_s - ratio; // causal pad for strided conv: kernel - stride
            int T_new = (T_cur + pad_s - K_s) / ratio + 1;
            std::vector<float> down_buf(C_out * T_new);
            conv1d_ggml(pctx, down_buf.data(), enc_buf.data(), C_cur, T_cur, stage.conv_w, stage.conv_b, ratio, pad_s,
                        0);
            enc_buf = std::move(down_buf);
            T_cur = T_new;
            C_cur = C_out;
        }
    }

    // Final: ELU → conv (C_cur → OD=512, kernel=last_kernel_size=3, causal)
    for (int i = 0; i < C_cur * T_cur; i++)
        enc_buf[i] = elu_f(enc_buf[i]);

    int last_K = (int)mi.seanet_last_kernel_size;
    int pad_last = last_K - 1; // causal
    std::vector<float> enc_out(OD * T_cur);
    if (se.final_conv_w) {
        conv1d_ggml(pctx, enc_out.data(), enc_buf.data(), C_cur, T_cur, se.final_conv_w, se.final_conv_b, 1, pad_last,
                    0);
    }
    int T_enc = T_cur; // encoder frame rate (200 Hz for 24kHz / 120 hop)

    if (pctx->verbosity >= 2)
        fprintf(stderr, "pocket_tts: seanet encode: %d samples → %d frames (C=%d)\n", n_samples, T_enc, OD);

    bench_mark("seanet");
    // 3. Encoder transformer (2L, causal, RoPE, LayerScale)
    // Convert to seq-first: (T_enc, OD)
    std::vector<float> xfmr_seq(T_enc * OD);
    for (int t = 0; t < T_enc; t++)
        for (int c = 0; c < OD; c++)
            xfmr_seq[t * OD + c] = enc_out[c * T_enc + t];

    // Apply input projection if present
    if (m.enc_xfmr_input_proj) {
        std::vector<float> proj(T_enc * OD);
        for (int t = 0; t < T_enc; t++)
            linear_f32(&proj[t * OD], &xfmr_seq[t * OD], m.enc_xfmr_input_proj, nullptr, OD, OD);
        xfmr_seq = std::move(proj);
    }

    mimi_transformer_forward(pctx, m.enc_transformer_layers, xfmr_seq.data(), T_enc, OD, (int)mi.xfmr_num_heads,
                             (int)mi.xfmr_dim_feedforward, (int)mi.xfmr_context);

    // Apply output projection if present
    if (m.enc_xfmr_output_proj) {
        std::vector<float> proj(T_enc * OD);
        for (int t = 0; t < T_enc; t++)
            linear_f32(&proj[t * OD], &xfmr_seq[t * OD], m.enc_xfmr_output_proj, nullptr, OD, OD);
        xfmr_seq = std::move(proj);
    }

    // Convert back to channels-first: (OD, T_enc)
    std::vector<float> enc_cf(OD * T_enc);
    for (int t = 0; t < T_enc; t++)
        for (int c = 0; c < OD; c++)
            enc_cf[c * T_enc + t] = xfmr_seq[t * OD + c];

    bench_mark("xfmr");
    // 4. Downsample: Conv1d(OD→LD, kernel=downsample_stride*2, stride=downsample_stride)
    // Causal: pad_left = kernel - stride, pad_right = 0. Upstream ConvDownsample1d pads with
    // pad_mode="replicate" (the first encoder frame repeated), unlike the zero-padded SEANet convs;
    // zero padding left latent frame 0 at cos 0.98 vs upstream (frames 1.. are unaffected).
    if (m.downsample_conv_w) {
        int DS = (int)mi.downsample_stride();
        int K_ds = (int)m.downsample_conv_w->ne[0];
        int pad_ds = K_ds - DS; // causal
        int T_down = (T_enc + pad_ds - K_ds) / DS + 1;
        std::vector<float> rep_cf((size_t)OD * (T_enc + pad_ds));
        for (int c = 0; c < OD; c++) {
            float* dst = &rep_cf[(size_t)c * (T_enc + pad_ds)];
            std::fill(dst, dst + pad_ds, enc_cf[(size_t)c * T_enc]);
            std::copy(&enc_cf[(size_t)c * T_enc], &enc_cf[(size_t)c * T_enc] + T_enc, dst + pad_ds);
        }
        std::vector<float> down_buf(LD * T_down);
        conv1d_ggml(pctx, down_buf.data(), rep_cf.data(), OD, T_enc + pad_ds, m.downsample_conv_w, m.downsample_conv_b,
                    DS, 0, 0);

        // Output: (T_down, LD) — allocate and return
        *n_frames_out = T_down;
        *latent_out = (float*)malloc((size_t)T_down * LD * sizeof(float));
        // Convert from channels-first (LD, T_down) to frame-major (T_down, LD)
        for (int t = 0; t < T_down; t++)
            for (int d = 0; d < LD; d++)
                (*latent_out)[t * LD + d] = down_buf[d * T_down + t];

        pocket_mimi_dump(*latent_out, (size_t)T_down * LD);

        if (pctx->verbosity >= 1)
            fprintf(stderr, "pocket_tts: mimi encode: %d samples → %d latent frames\n", n_samples, T_down);
    }
}

// ── SentencePiece tokenizer ──────────────────────────────────────
// Uses core_spm::tokenize (Viterbi unigram segmenter) with the vocab
// and scores loaded from the GGUF tokenizer.ggml.tokens/scores arrays.
static std::vector<int32_t> tokenize_text(pocket_tts_context* pctx, const char* text) {
    const auto& m = pctx->model;
    if (m.token_to_id.empty()) {
        fprintf(stderr, "pocket_tts: tokenizer not loaded, cannot tokenize\n");
        return {};
    }

    core_spm::Config cfg;
    cfg.unk_id = m.unk_id;
    cfg.merge_consecutive_unk = false; // pocket-tts SPM does not merge
    cfg.unk_penalty = -100.0f;

    return core_spm::tokenize(std::string(text), m.token_to_id, m.spm_scores, cfg,
                              /*prepend_space=*/true);
}

} // namespace

// ── Public C API ───────────────────────────────────────────────────

struct pocket_tts_context_params pocket_tts_context_default_params(void) {
    return {
        /* n_threads       */ 4,
        /* verbosity       */ 1,
        /* use_gpu         */ true,
        /* temperature     */ 0.7f,
        /* seed            */ 0,
        /* lsd_decode_steps */ 1,
        /* noise_clamp     */ 3.0f,
        /* eos_threshold   */ 0.5f,
        /* max_audio_frames */ 0,
    };
}

struct pocket_tts_context* pocket_tts_init_from_file(const char* path_model, struct pocket_tts_context_params params) {
    if (!path_model)
        return nullptr;

    auto* ctx = new pocket_tts_context();
    ctx->params = params;
    ctx->verbosity = params.verbosity;

    // Seed RNG
    if (params.seed != 0) {
        ctx->rng.seed((uint32_t)params.seed);
    } else {
        std::random_device rd;
        ctx->rng.seed(rd());
    }

    // ── Pass 1: metadata (hparams + tokenizer) ──
    struct gguf_context* meta = core_gguf::open_metadata(path_model);
    if (!meta) {
        fprintf(stderr, "pocket_tts: failed to load GGUF: %s\n", path_model);
        delete ctx;
        return nullptr;
    }

    // Verify architecture
    std::string arch = gguf_get_str(meta, "general.architecture", "");
    if (arch != "pocket-tts") {
        fprintf(stderr, "pocket_tts: expected arch 'pocket-tts', got '%s'\n", arch.c_str());
        core_gguf::free_metadata(meta);
        delete ctx;
        return nullptr;
    }

    // Load hyperparameters
    if (!load_hparams(meta, ctx->model)) {
        fprintf(stderr, "pocket_tts: failed to load hyperparameters\n");
        core_gguf::free_metadata(meta);
        delete ctx;
        return nullptr;
    }

    // Load tokenizer (reads from GGUF KV metadata, not tensors)
    load_tokenizer(meta, nullptr, ctx->model);

    core_gguf::free_metadata(meta);

    // ── Init backends ──
    ctx->backend_cpu = core_cpu_backend::init();
    if (!ctx->backend_cpu) {
        fprintf(stderr, "pocket_tts: failed to init CPU backend\n");
        delete ctx;
        return nullptr;
    }
    core_cpu_backend::set_n_threads(ctx->backend_cpu, params.n_threads);

    ctx->backend = params.use_gpu ? crispasr_init_gpu_backend(params.n_threads) : ctx->backend_cpu;
    if (!ctx->backend)
        ctx->backend = ctx->backend_cpu;

    if (ctx->verbosity >= 1 && ctx->backend != ctx->backend_cpu) {
        fprintf(stderr, "pocket_tts: using GPU backend: %s\n", ggml_backend_name(ctx->backend));
    }

    // ── Pass 2: load weights via core_gguf (mmap, backend buffer) ──
    // Weights must stay CPU-accessible because the flow head + AR loop use
    // eager CPU code (tensor_f32_data) that reads t->data directly.
    // The sched auto-copies to GPU for graph ops (backbone_forward_ggml,
    // mimi_decode_ggml).
    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(path_model, ctx->backend_cpu, "pocket_tts", wl)) {
        fprintf(stderr, "pocket_tts: failed to load weights from '%s'\n", path_model);
        delete ctx;
        return nullptr;
    }
    ctx->ctx_w = wl.ctx;
    ctx->buf_w = wl.buf;
    ctx->enc_convs.on_cpu = true;
    ctx->dec_convs.on_cpu = core_cpu_backend::is_cpu(ctx->backend);

    // Bind tensors into model structs
    if (!load_flow_lm_tensors(wl.tensors, ctx->model)) {
        fprintf(stderr, "pocket_tts: failed to load FlowLM tensors\n");
        delete ctx;
        return nullptr;
    }

    // Apply model-level FlowLM defaults when caller kept generic defaults.
    if (ctx->model.flow_lm_hp.eos_threshold > -1e8f && std::fabs(params.eos_threshold - 0.5f) < 1e-6f) {
        ctx->params.eos_threshold = ctx->model.flow_lm_hp.eos_threshold;
    }
    if (ctx->model.flow_lm_hp.lsd_decode_steps > 0 && params.lsd_decode_steps == 1) {
        ctx->params.lsd_decode_steps = (int)ctx->model.flow_lm_hp.lsd_decode_steps;
    }

    // Preload embedded default voice conditioning (e.g. Gradium Phonon-31M) if present.
    if (ctx->model.default_voice != nullptr) {
        const int64_t ne0 = ctx->model.default_voice->ne[0];
        const int64_t ne1 = ctx->model.default_voice->ne[1];
        if (ne0 == (int64_t)ctx->model.flow_lm_hp.d_model && ne1 > 0) {
            const float* dv = tensor_f32_data(ctx->model.default_voice);
            ctx->voice_conditioning.assign(dv, dv + (size_t)(ne0 * ne1));
            ctx->has_voice_state = true;
            ctx->n_voice_frames = (int)ne1;
            if (ctx->verbosity >= 1) {
                fprintf(stderr, "pocket_tts: preloaded embedded default voice (%lld frames)\n", (long long)ne1);
            }
        }
    }

    load_mimi_decoder_tensors(wl.tensors, ctx->model);
    load_mimi_encoder_tensors(wl.tensors, ctx->model);

    // Permute SEANet decoder ConvTranspose1d weights for decomposed col2im path
    {
        auto& sd = ctx->model.seanet_dec;
        const int n = (int)sd.stages.size();
        if (n > 0) {
            std::vector<ggml_tensor*> srcs(n);
            std::vector<ggml_tensor**> dsts(n);
            for (int i = 0; i < n; i++) {
                srcs[i] = sd.stages[i].convtr_w;
                dsts[i] = &sd.stages[i].convtr_w_perm;
            }
            // Allocate permuted weights on the GPU backend (ctx->backend)
            // so the ggml scheduler doesn't need cross-backend copies
            // during mimi_decode_ggml. CPU-resident permuted weights
            // trigger scheduler cross-backend copy bugs (see upstream
            // PR #10 / #11) that corrupt the data on Vulkan and Metal.
            core_convt::permute_convt1d_weights_batch(srcs.data(), dsts.data(), n, ctx->backend, &ctx->ctx_perm,
                                                      &ctx->buf_perm);
        }
    }

    // ── Create backend scheduler ──
    {
        ggml_backend_t backends[2];
        int n_be = 0;
        backends[n_be++] = ctx->backend;
        if (ctx->backend_cpu != ctx->backend)
            backends[n_be++] = ctx->backend_cpu;
        ctx->sched = ggml_backend_sched_new(backends, nullptr, n_be,
                                            /*graph_size=*/16384,
                                            /*parallel=*/false, /*op_offload=*/false);
        if (!ctx->sched) {
            fprintf(stderr, "pocket_tts: failed to create backend scheduler\n");
            delete ctx;
            return nullptr;
        }
    }

    if (ctx->verbosity >= 1) {
        const auto& h = ctx->model.flow_lm_hp;
        const auto& mi = ctx->model.mimi_hp;
        fprintf(stderr, "pocket_tts: loaded %zu tensors\n", wl.tensors.size());
        fprintf(stderr, "  FlowLM: %u layers, %u heads, %u dim, latent=%u\n", h.num_layers, h.num_heads, h.d_model,
                h.latent_dim);
        fprintf(stderr, "  Flow head: %u dim, %u depth\n", ctx->model.flow_head_hp.flow_dim,
                ctx->model.flow_head_hp.flow_depth);
        fprintf(stderr, "  Mimi: %u Hz, frame_rate=%.1f, hop=%u\n", mi.sample_rate, mi.frame_rate(), mi.hop_length());
        fprintf(stderr, "  Voice cloning: %s\n", ctx->model.has_voice_cloning ? "yes" : "no");
        fprintf(stderr, "  Tokenizer: %zu pieces (unk_id=%d)\n", ctx->model.id_to_token.size(), ctx->model.unk_id);
        fprintf(stderr, "  Mimi tensors: quant_proj=%s upsample=%s seanet_init=%s seanet_final=%s\n",
                ctx->model.quant_proj_w ? "ok" : "MISSING", ctx->model.upsample_conv_w ? "ok" : "MISSING",
                ctx->model.seanet_dec.initial_conv_w ? "ok" : "MISSING",
                ctx->model.seanet_dec.final_conv_w ? "ok" : "MISSING");
        fprintf(stderr, "  Backbone layers[0]: in_proj=%s out_proj=%s ffn1=%s ffn2=%s\n",
                ctx->model.backbone_layers[0].attn_in_proj ? "ok" : "MISSING",
                ctx->model.backbone_layers[0].attn_out_proj ? "ok" : "MISSING",
                ctx->model.backbone_layers[0].ffn_linear1 ? "ok" : "MISSING",
                ctx->model.backbone_layers[0].ffn_linear2 ? "ok" : "MISSING");
    }

    return ctx;
}

void pocket_tts_free(struct pocket_tts_context* ctx) {
    if (!ctx)
        return;
    // Drop this model's dequantized weights from the file-scope cache. It is
    // keyed by tensor data pointer, which the allocator may hand back to a
    // subsequently loaded model; without this, that model would read stale
    // entries — i.e. this model's weights. (A per-model cache would be the
    // fuller fix; see tensor_f32_data.)
    g_f16_cache.clear();
    kv_live_free(ctx->backbone_kv);
    flow_graph_free(ctx->flow_graph);
    if (ctx->buf_perm)
        ggml_backend_buffer_free(ctx->buf_perm);
    if (ctx->ctx_perm)
        ggml_free(ctx->ctx_perm);
    if (ctx->sched)
        ggml_backend_sched_free(ctx->sched);
    if (ctx->buf_w)
        core_gguf::release_weight_buffer(ctx->buf_w);
    if (ctx->ctx_w)
        ggml_free(ctx->ctx_w);
    if (ctx->backend && ctx->backend != ctx->backend_cpu)
        ggml_backend_free(ctx->backend);
    if (ctx->backend_cpu)
        ggml_backend_free(ctx->backend_cpu);
    delete ctx;
}

float* pocket_tts_synthesize(struct pocket_tts_context* ctx, const char* text, int* n_samples) {
    if (!ctx || !text || !n_samples)
        return nullptr;
    *n_samples = 0;

    const auto& m = ctx->model;
    const auto& hp = m.flow_lm_hp;
    const int D = (int)hp.d_model;
    const int LD = (int)hp.latent_dim;
    const int lsd_steps = ctx->params.lsd_decode_steps;

    // --- diff/debug hooks (env-gated; paths from env value, never hardcoded) ---
    // POCKET_DUMP_DIR=d : write stage dumps under dir d
    //   cpp_token_ids.i32    — token ID sequence
    //   cpp_text_emb.f32     — (n_tokens, d_model) text embeddings
    //   cpp_latents.f32      — (n_frames, latent_dim) AR latent sequence
    //   cpp_pcm.f32          — final PCM
    // POCKET_FORCE_LATENTS=f : teacher-force AR latents from file f
    const char* pocket_dump_dir = crispasr_env::get("CRISPASR_POCKET_DUMP_DIR");
    const char* pocket_force_lat = crispasr_env::get("CRISPASR_POCKET_FORCE_LATENTS");
    auto dump_path = [&](const char* name) -> std::string {
        return std::string(pocket_dump_dir ? pocket_dump_dir : ".") + "/" + name;
    };

    pocket_tts_bench_stage _bs_synth("synthesize");

    // 1. Tokenize text
    std::vector<int32_t> tokens = tokenize_text(ctx, text);
    if (tokens.empty()) {
        if (ctx->verbosity >= 1)
            fprintf(stderr, "pocket_tts: empty text after tokenization\n");
        return nullptr;
    }

    if (ctx->verbosity >= 2)
        fprintf(stderr, "pocket_tts: tokenized %zu tokens\n", tokens.size());

    // Dump token IDs
    if (pocket_dump_dir) {
        FILE* f = fopen(dump_path("cpp_token_ids.i32").c_str(), "wb");
        if (f) {
            fwrite(tokens.data(), sizeof(int32_t), tokens.size(), f);
            fclose(f);
        }
        fprintf(stderr, "POCKET_DUMP_DIR: wrote cpp_token_ids.i32 (%zu tokens)\n", tokens.size());
        // Also print IDs for quick inspection
        fprintf(stderr, "  tokens:");
        for (size_t i = 0; i < tokens.size() && i < 30; i++)
            fprintf(stderr, " %d", tokens[i]);
        if (tokens.size() > 30)
            fprintf(stderr, " ...");
        fprintf(stderr, "\n");
    }

    // Determine max audio frames
    int max_frames = ctx->params.max_audio_frames;
    if (max_frames <= 0) {
        // Heuristic: ~12.5 frames per second, ~0.5s per token, min 25 frames (2s)
        max_frames = std::max(25, (int)(tokens.size() * 6));
        max_frames = std::min(max_frames, 500); // ~40s max
    }
    // Allow env override for testing
    if (const char* mf_env = crispasr_env::get("CRISPASR_POCKET_MAX_FRAMES")) {
        max_frames = std::atoi(mf_env);
        if (max_frames <= 0)
            max_frames = 25;
    }
    // POCKET_FORCE_LATENTS teacher-forces a fixed frame count; the actual file
    // is read below, but the KV cache must be sized for it HERE (the override
    // used to happen after kv_cache_init, so a short prompt undersized the cache
    // and the forced loop overflowed it → SIGSEGV). Peek the frame count from
    // the file size so max_seq covers it.
    if (pocket_force_lat && LD > 0) {
        FILE* pf = fopen(pocket_force_lat, "rb");
        if (pf) {
            fseek(pf, 0, SEEK_END);
            long sz = ftell(pf);
            fclose(pf);
            int forced_frames = (int)(sz / (long)sizeof(float) / LD);
            if (forced_frames > 0)
                max_frames = forced_frames;
        }
    }

    // 2. Initialize KV cache for backbone
    int n_voice = ctx->has_voice_state ? ctx->n_voice_frames : 0;
    int max_seq = n_voice + (int)tokens.size() + max_frames + 2;
    kv_cache_init(ctx->backbone_kv, (int)hp.num_layers, max_seq, (int)hp.num_heads, (int)hp.head_dim());
    kv_cache_reset(ctx->backbone_kv);

    // 2b. Voice conditioning prefill (if set via set_voice)
    if (ctx->has_prepared_voice_state && n_voice > 0) {
        const size_t frame_stride = (size_t)hp.num_heads * hp.head_dim();
        const size_t compact_layer_stride = (size_t)n_voice * frame_stride;
        for (int l = 0; l < (int)hp.num_layers; ++l) {
            memcpy(kv_k_ptr(ctx->backbone_kv, l, 0), ctx->prepared_voice_k.data() + (size_t)l * compact_layer_stride,
                   compact_layer_stride * sizeof(float));
            memcpy(kv_v_ptr(ctx->backbone_kv, l, 0), ctx->prepared_voice_v.data() + (size_t)l * compact_layer_stride,
                   compact_layer_stride * sizeof(float));
        }
        ctx->backbone_kv.offset = n_voice;
        if (ctx->verbosity >= 1)
            fprintf(stderr, "pocket_tts: prepared voice state loaded: %d frames\n", n_voice);
    } else if (ctx->has_voice_state && n_voice > 0) {
        std::vector<float> backbone_out(D);
        backbone_run(ctx, ctx->voice_conditioning.data(), n_voice, backbone_out.data());
        if (ctx->verbosity >= 1)
            fprintf(stderr, "pocket_tts: voice conditioning prefill: %d frames\n", n_voice);
    }

    // 3. Prefill: embed text tokens and run through backbone
    const float* embed_data = tensor_f32_data(m.conditioner_embed);
    std::vector<float> text_emb; // (n_tokens, D)
    text_emb.reserve(tokens.size() * D);
    for (int32_t tok : tokens) {
        if (tok < 0 || tok > (int32_t)hp.n_bins)
            tok = 0; // clamp to valid range

        // Look up embedding (conditioner_embed is (n_bins+1, lut_dim))
        const float* emb = &embed_data[tok * D];
        text_emb.insert(text_emb.end(), emb, emb + D);
    }
    {
        std::vector<float> backbone_out(D);
        backbone_run(ctx, text_emb.data(), (int)tokens.size(), backbone_out.data());
    }

    if (ctx->verbosity >= 2)
        fprintf(stderr, "pocket_tts: prefill done, %zu positions cached\n", tokens.size());

    // Dump text embeddings
    if (pocket_dump_dir) {
        FILE* f = fopen(dump_path("cpp_text_emb.f32").c_str(), "wb");
        if (f) {
            fwrite(text_emb.data(), sizeof(float), text_emb.size(), f);
            fclose(f);
        }
        fprintf(stderr, "POCKET_DUMP_DIR: wrote cpp_text_emb.f32 (%zu x %d)\n", tokens.size(), D);
    }

    // 4. AR loop: generate audio latents
    std::vector<float> latent_sequence; // (n_gen_frames * LD)
    latent_sequence.reserve(max_frames * LD);

    // Teacher-force latents if requested (for diff-testing)
    std::vector<float> forced_latents;
    if (pocket_force_lat) {
        FILE* ff = fopen(pocket_force_lat, "rb");
        if (ff) {
            fseek(ff, 0, SEEK_END);
            long sz = ftell(ff);
            fseek(ff, 0, SEEK_SET);
            forced_latents.resize(sz / sizeof(float));
            if (fread(forced_latents.data(), sizeof(float), forced_latents.size(), ff) != forced_latents.size())
                forced_latents.clear();
            fclose(ff);
            int forced_frames = (int)(forced_latents.size() / LD);
            max_frames = forced_frames;
            fprintf(stderr, "POCKET_FORCE_LATENTS: teacher-forcing %d frames from %s\n", forced_frames,
                    pocket_force_lat);
        }
    }

    // BOS: use the learned bos_emb projected through input_linear
    std::vector<float> bos_proj(D);
    const float* bos_data = tensor_f32_data(m.bos_emb);
    linear_f32(bos_proj.data(), bos_data, m.input_linear, nullptr, D, LD);
    const float* cond_bias = m.cond_sum_bias ? tensor_f32_data(m.cond_sum_bias) : nullptr;
    if (cond_bias) {
        for (int i = 0; i < D; ++i)
            bos_proj[i] += cond_bias[i];
    }

    // First AR step uses BOS embedding
    std::vector<float> prev_input(D);
    vec_copy(prev_input.data(), bos_proj.data(), D);

    int frames_after_eos = 0;
    const int eos_grace_frames = 3; // continue a few frames after EOS for tail

    std::normal_distribution<float> noise_dist(0.0f, 1.0f);

    // §235 measurement: split the AR-loop wall between the backbone step and
    // the flow net so we know which to optimize (POCKET_TTS_BENCH=1).
    double t_backbone_ms = 0.0, t_flow_ms = 0.0;
    const bool _pt_bench = pocket_tts_bench_enabled();

    for (int frame = 0; frame < max_frames; frame++) {
        // Run backbone on current input
        std::vector<float> backbone_out(D);
        auto _t_bb0 = std::chrono::steady_clock::now();
        backbone_run(ctx, prev_input.data(), 1, backbone_out.data());
        if (_pt_bench)
            t_backbone_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t_bb0).count();

        // Dump step-0 backbone output for diff testing
        if (frame == 0 && pocket_dump_dir) {
            FILE* f = fopen(dump_path("cpp_backbone_out0.f32").c_str(), "wb");
            if (f) {
                fwrite(backbone_out.data(), sizeof(float), D, f);
                fclose(f);
            }
            fprintf(stderr, "POCKET_DUMP_DIR: wrote cpp_backbone_out0.f32 (%d floats)\n", D);
        }

        // Check EOS (skip if teacher-forcing)
        if (forced_latents.empty() && check_eos(ctx, backbone_out.data())) {
            frames_after_eos++;
            if (frames_after_eos >= eos_grace_frames) {
                if (ctx->verbosity >= 2)
                    fprintf(stderr, "pocket_tts: EOS at frame %d\n", frame);
                break;
            }
        }

        std::vector<float> latent(LD);
        if (!forced_latents.empty()) {
            // Teacher-force: use reference latent
            vec_copy(latent.data(), &forced_latents[frame * LD], LD);
        } else {
            // Sample noise
            std::vector<float> noise(LD);
            // Allow forcing step-0 noise from file for diff testing
            bool noise_forced = false;
            if (frame == 0) {
                const char* nf = crispasr_env::get("CRISPASR_POCKET_FORCE_NOISE");
                if (nf) {
                    FILE* fn = fopen(nf, "rb");
                    if (fn) {
                        if (fread(noise.data(), sizeof(float), LD, fn) == (size_t)LD)
                            noise_forced = true;
                        fclose(fn);
                        fprintf(stderr, "POCKET_FORCE_NOISE: loaded %d floats from %s\n", LD, nf);
                    }
                }
            }
            if (!noise_forced) {
                float temp = ctx->params.temperature;
                float noise_clamp = ctx->params.noise_clamp;
                for (int i = 0; i < LD; i++) {
                    float n = noise_dist(ctx->rng) * std::sqrt(temp);
                    if (noise_clamp > 0.0f)
                        n = std::max(-noise_clamp, std::min(noise_clamp, n));
                    noise[i] = n;
                }
            }

            // Dump step-0 noise
            if (frame == 0 && pocket_dump_dir) {
                std::string p = dump_path("cpp_noise0.f32");
                FILE* f = fopen(p.c_str(), "wb");
                if (f) {
                    fwrite(noise.data(), sizeof(float), LD, f);
                    fclose(f);
                }
            }

            // Flow net: predict latent from backbone output + noise
            auto _t_fl0 = std::chrono::steady_clock::now();
            flow_net_forward(ctx, backbone_out.data(), noise.data(), lsd_steps, latent.data());
            if (_pt_bench)
                t_flow_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t_fl0).count();
        }

        // Append to sequence
        latent_sequence.insert(latent_sequence.end(), latent.begin(), latent.end());

        // Project latent back to d_model for next step input
        linear_f32(prev_input.data(), latent.data(), m.input_linear, nullptr, D, LD);
        if (cond_bias) {
            for (int i = 0; i < D; ++i)
                prev_input[i] += cond_bias[i];
        }

        if (ctx->verbosity >= 2 && (frame + 1) % 50 == 0)
            fprintf(stderr, "pocket_tts: generated %d frames\n", frame + 1);
    }

    int n_gen_frames = (int)(latent_sequence.size() / LD);
    if (ctx->verbosity >= 1)
        fprintf(stderr, "pocket_tts: generated %d audio frames (%.1f s at 12.5 Hz)\n", n_gen_frames,
                n_gen_frames / 12.5f);
    if (_pt_bench && n_gen_frames > 0)
        fprintf(stderr,
                "  pocket_tts_bench: ar_loop backbone=%.1f ms (%.2f/frame)  flow=%.1f ms (%.2f/frame)  frames=%d\n",
                t_backbone_ms, t_backbone_ms / n_gen_frames, t_flow_ms, t_flow_ms / n_gen_frames, n_gen_frames);

    // Dump latent sequence
    if (pocket_dump_dir && n_gen_frames > 0) {
        FILE* f = fopen(dump_path("cpp_latents.f32").c_str(), "wb");
        if (f) {
            fwrite(latent_sequence.data(), sizeof(float), latent_sequence.size(), f);
            fclose(f);
        }
        fprintf(stderr, "POCKET_DUMP_DIR: wrote cpp_latents.f32 (%d x %d)\n", n_gen_frames, LD);
    }

    if (n_gen_frames == 0)
        return nullptr;

    // 5. Mimi decode: latent sequence -> PCM
    float* pcm = nullptr;
    int pcm_samples = 0;
    {
        pocket_tts_bench_stage _bs("mimi_decode");
        // CRISPASR_POCKET_MANUAL_MIMI=1 forces the manual CPU Mimi path.
        bool force_cpu_mimi = crispasr_env::get("CRISPASR_POCKET_MANUAL_MIMI") != nullptr;

        // Vulkan workgroup-limit guard (issue #256). The Mimi decoder transformer
        // dispatches ~T_xfmr^2 workgroups over the causal attention (T_xfmr scales
        // with n_gen_frames); on constrained iGPUs (e.g. AMD 780M / gfx1103) this
        // exceeds maxComputeWorkGroupCount[0] and ggml-vulkan aborts. Fall back to
        // the (validated) CPU Mimi path for long generations. Threshold is
        // conservative and overridable: POCKET_VULKAN_MIMI_MAX_FRAMES=<n> tunes it,
        // <=0 disables the guard (always attempt GPU).
        if (!force_cpu_mimi && ctx->backend) {
            const char* be_name = ggml_backend_name(ctx->backend);
            if (be_name && strstr(be_name, "Vulkan")) {
                int max_frames = 120;
                if (const char* env = crispasr_env::get("CRISPASR_POCKET_VULKAN_MIMI_MAX_FRAMES"))
                    max_frames = atoi(env);
                if (max_frames > 0 && n_gen_frames > max_frames) {
                    force_cpu_mimi = true;
                    if (ctx->verbosity >= 1)
                        fprintf(stderr,
                                "pocket_tts: Vulkan workgroup-limit guard triggered (%d frames > %d), "
                                "falling back to CPU Mimi decode\n",
                                n_gen_frames, max_frames);
                }
            }
        }

        if (force_cpu_mimi) {
            mimi_decode(ctx, latent_sequence.data(), n_gen_frames, &pcm, &pcm_samples);
        } else {
            mimi_decode_ggml(ctx, latent_sequence.data(), n_gen_frames, &pcm, &pcm_samples);
        }
    }

    if (!pcm || pcm_samples <= 0) {
        if (ctx->verbosity >= 1)
            fprintf(stderr, "pocket_tts: mimi_decode failed\n");
        return nullptr;
    }

    if (ctx->verbosity >= 1)
        fprintf(stderr, "pocket_tts: decoded %d PCM samples (%.2f s at %u Hz)\n", pcm_samples,
                (float)pcm_samples / m.mimi_hp.sample_rate, m.mimi_hp.sample_rate);

    // Dump PCM
    if (pocket_dump_dir && pcm_samples > 0) {
        FILE* f = fopen(dump_path("cpp_pcm.f32").c_str(), "wb");
        if (f) {
            fwrite(pcm, sizeof(float), pcm_samples, f);
            fclose(f);
        }
        fprintf(stderr, "POCKET_DUMP_DIR: wrote cpp_pcm.f32 (%d samples)\n", pcm_samples);
    }

    *n_samples = pcm_samples;
    return pcm;
}

void pocket_tts_pcm_free(float* pcm) {
    free(pcm);
}

int pocket_tts_set_voice(struct pocket_tts_context* ctx, const float* ref_pcm_24khz, int n_ref_samples) {
    if (!ctx || !ref_pcm_24khz || n_ref_samples <= 0)
        return -1;
    if (!ctx->model.has_voice_cloning) {
        fprintf(stderr, "pocket_tts: voice cloning requires encoder weights in GGUF\n");
        return -1;
    }

    const auto& m = ctx->model;
    const int D = (int)m.flow_lm_hp.d_model;
    const int LD = (int)m.mimi_hp.inner_dim;

    // §224: conditioning latents are deterministic per (encoder weights,
    // reference PCM), cost ~2 s to compute (39 s before the ggml mimi port)
    // and only ~17 KB to store — cache them on disk in the shared crispasr
    // cache dir, keyed by an FNV-1a hash of the PCM and an encoder-weight
    // fingerprint. CRISPASR_POCKET_VOICE_CACHE=0 disables.
    std::string latent_cache_path;
    {
        const char* e = std::getenv("CRISPASR_POCKET_VOICE_CACHE");
        const bool cache_on = !(e && *e && *e == '0');
        if (cache_on && m.seanet_enc.initial_conv_w) {
            uint64_t h = 1469598103934665603ull; // FNV-1a 64
            auto mix = [&h](const void* p, size_t n) {
                const uint8_t* b = (const uint8_t*)p;
                for (size_t i = 0; i < n; i++) {
                    h ^= b[i];
                    h *= 1099511628211ull;
                }
            };
            mix(ref_pcm_24khz, (size_t)n_ref_samples * sizeof(float));
            mix(&n_ref_samples, sizeof(n_ref_samples));
            // Encoder fingerprint: first bytes + total size of the initial conv.
            ggml_tensor* fp = m.seanet_enc.initial_conv_w;
            size_t fp_n = std::min<size_t>(4096, ggml_nbytes(fp));
            std::vector<uint8_t> fp_buf(fp_n);
            ggml_backend_tensor_get(fp, fp_buf.data(), 0, fp_n);
            mix(fp_buf.data(), fp_n);
            uint64_t total = (uint64_t)ggml_nbytes(fp);
            mix(&total, sizeof(total));
            // Encoder-algorithm version: bump whenever mimi_encode's output changes so
            // cached latents from an older encoder are not reused (v2: replicate-padded downsample).
            static const char kEncoderVersion[] = "mimi-encode-v2-replicate-downsample";
            mix(kEncoderVersion, sizeof(kEncoderVersion));

            char name[64];
            snprintf(name, sizeof(name), "pocket-voice-%016llx.latents", (unsigned long long)h);
            // Same resolution order as crispasr_cache::dir() (which lives in
            // crispasr-lib, ABOVE this target — can't link it from here):
            // CRISPASR_CACHE_DIR → CRISPASR_MODELS_DIR → $HOME/.cache/crispasr.
            std::string cdir;
            if (const char* d = std::getenv("CRISPASR_CACHE_DIR"); d && *d)
                cdir = d;
            else if (const char* d2 = std::getenv("CRISPASR_MODELS_DIR"); d2 && *d2)
                cdir = d2;
            else if (const char* home = std::getenv("HOME"); home && *home)
                cdir = std::string(home) + "/.cache/crispasr";
            std::error_code ec;
            if (!cdir.empty() &&
                (std::filesystem::is_directory(cdir, ec) || std::filesystem::create_directories(cdir, ec)))
                latent_cache_path = cdir + "/" + name;
        }
    }

    // 1. Encode reference audio -> latents (or load from the cache)
    float* ref_latents = nullptr;
    int n_ref_frames = 0;
    if (!latent_cache_path.empty()) {
        if (FILE* f = fopen(latent_cache_path.c_str(), "rb")) {
            uint32_t magic = 0, nf = 0, ld = 0;
            if (fread(&magic, 4, 1, f) == 1 && magic == 0x50564c31u /* 'PVL1' */ && fread(&nf, 4, 1, f) == 1 &&
                fread(&ld, 4, 1, f) == 1 && (int)ld == LD && nf > 0 && nf < 1000000) {
                ref_latents = (float*)malloc((size_t)nf * LD * sizeof(float));
                if (ref_latents && fread(ref_latents, sizeof(float), (size_t)nf * LD, f) == (size_t)nf * LD) {
                    n_ref_frames = (int)nf;
                    if (ctx->verbosity >= 1)
                        fprintf(stderr, "pocket_tts: voice latents loaded from cache (%d frames)\n", n_ref_frames);
                } else {
                    free(ref_latents);
                    ref_latents = nullptr;
                }
            }
            fclose(f);
        }
    }
    if (!ref_latents) {
        mimi_encode(ctx, ref_pcm_24khz, n_ref_samples, &ref_latents, &n_ref_frames);
        if (ref_latents && n_ref_frames > 0 && !latent_cache_path.empty()) {
            std::string tmp = latent_cache_path + ".tmp";
            if (FILE* f = fopen(tmp.c_str(), "wb")) {
                uint32_t magic = 0x50564c31u, nf = (uint32_t)n_ref_frames, ld = (uint32_t)LD;
                bool ok = fwrite(&magic, 4, 1, f) == 1 && fwrite(&nf, 4, 1, f) == 1 && fwrite(&ld, 4, 1, f) == 1 &&
                          fwrite(ref_latents, sizeof(float), (size_t)nf * LD, f) == (size_t)nf * LD;
                fclose(f);
                if (ok)
                    rename(tmp.c_str(), latent_cache_path.c_str());
                else
                    remove(tmp.c_str());
            }
        }
    }
    if (!ref_latents || n_ref_frames <= 0) {
        fprintf(stderr, "pocket_tts: mimi_encode failed for voice reference\n");
        return -1;
    }

    // 2. Project through speaker_proj: (n_frames, inner_dim) -> (n_frames, d_model)
    ctx->voice_conditioning.resize(n_ref_frames * D);
    for (int f = 0; f < n_ref_frames; f++) {
        linear_f32(&ctx->voice_conditioning[f * D], &ref_latents[f * LD], m.speaker_proj, nullptr, D, LD);
    }
    free(ref_latents);

    // 3. If insert_bos_before_voice, prepend bos_before_voice
    if (m.flow_lm_hp.insert_bos_before_voice && m.bos_before_voice) {
        std::vector<float> new_cond(D + n_ref_frames * D);
        const float* bos_v = tensor_f32_data(m.bos_before_voice);
        memcpy(new_cond.data(), bos_v, D * sizeof(float));
        memcpy(new_cond.data() + D, ctx->voice_conditioning.data(), n_ref_frames * D * sizeof(float));
        ctx->voice_conditioning = std::move(new_cond);
        n_ref_frames += 1;
    }

    ctx->n_voice_frames = n_ref_frames;
    ctx->has_voice_state = true;
    ctx->has_prepared_voice_state = false;
    ctx->prepared_voice_k.clear();
    ctx->prepared_voice_v.clear();

    if (ctx->verbosity >= 1)
        fprintf(stderr, "pocket_tts: voice conditioning set (%d frames)\n", n_ref_frames);

    return 0;
}

int pocket_tts_load_voice_embedding(struct pocket_tts_context* ctx, const char* path) {
    if (!ctx || !path || !*path)
        return -1;
    try {
        FILE* f = fopen(path, "rb");
        if (!f)
            throw std::runtime_error("cannot open file");
        uint64_t header_len = 0;
        if (fread(&header_len, sizeof(header_len), 1, f) != 1 || header_len == 0 || header_len > 16 * 1024 * 1024) {
            fclose(f);
            throw std::runtime_error("invalid safetensors header length");
        }
        std::string header((size_t)header_len, '\0');
        if (fread(header.data(), 1, header.size(), f) != header.size()) {
            fclose(f);
            throw std::runtime_error("truncated safetensors header");
        }
        if (fseek(f, 0, SEEK_END) != 0) {
            fclose(f);
            throw std::runtime_error("cannot determine file size");
        }
        const long file_size_long = ftell(f);
        if (file_size_long < 0) {
            fclose(f);
            throw std::runtime_error("cannot determine file size");
        }
        const uint64_t file_size = (uint64_t)file_size_long;
        const uint64_t data_base = 8 + header_len;
        const auto root = nlohmann::json::parse(header);
        const int layers = (int)ctx->model.flow_lm_hp.num_layers;
        const int heads = (int)ctx->model.flow_lm_hp.num_heads;
        const int head_dim = (int)ctx->model.flow_lm_hp.head_dim();
        int frames = -1;
        std::vector<float> keys, values;

        auto read_tensor = [&](const nlohmann::json& info, void* dst, size_t bytes) {
            if (!info.contains("data_offsets") || info["data_offsets"].size() != 2)
                throw std::runtime_error("tensor has invalid data_offsets");
            uint64_t begin = info["data_offsets"][0].get<uint64_t>();
            uint64_t end = info["data_offsets"][1].get<uint64_t>();
            if (end < begin || end - begin != bytes || data_base > file_size || begin > file_size - data_base ||
                bytes > file_size - data_base - begin)
                throw std::runtime_error("tensor data range is invalid");
            if (fseek(f, (long)(data_base + begin), SEEK_SET) != 0 || fread(dst, 1, bytes, f) != bytes)
                throw std::runtime_error("failed to read tensor data");
        };

        for (int l = 0; l < layers; ++l) {
            const std::string prefix = "transformer.layers." + std::to_string(l) + ".self_attn/";
            const std::string cache_name = prefix + "cache";
            const std::string offset_name = prefix + "offset";
            const std::string current_end_name = prefix + "current_end";
            if (!root.contains(cache_name))
                throw std::runtime_error("missing " + cache_name);
            const auto& info = root.at(cache_name);
            if (info.value("dtype", "") != "F32" || !info.contains("shape"))
                throw std::runtime_error(cache_name + " must be F32 with a shape");
            std::vector<int64_t> shape = info.at("shape").get<std::vector<int64_t>>();
            int64_t tensor_frames = 0;
            if (shape.size() == 5 && shape[0] == 2 && shape[1] == 1)
                tensor_frames = shape[2];
            else if (shape.size() == 4 && shape[0] == 2)
                tensor_frames = shape[1];
            else
                throw std::runtime_error(cache_name + " must have shape [2,1,T,H,D] or [2,T,H,D]");
            if (tensor_frames <= 0 || tensor_frames > 100000 || shape[shape.size() - 2] != heads ||
                shape.back() != head_dim)
                throw std::runtime_error(cache_name + " does not match this model");
            if (frames < 0)
                frames = (int)tensor_frames;
            if (frames != tensor_frames)
                throw std::runtime_error("voice cache layer frame counts disagree");
            int64_t offset = -1;
            if (root.contains(offset_name)) {
                const auto& oi = root.at(offset_name);
                if (oi.value("dtype", "") != "I64")
                    throw std::runtime_error(offset_name + " must be I64");
                read_tensor(oi, &offset, sizeof(offset));
            } else if (root.contains(current_end_name)) {
                const auto shape2 = root.at(current_end_name).at("shape").get<std::vector<int64_t>>();
                if (shape2.empty())
                    throw std::runtime_error(current_end_name + " has no extent");
                offset = shape2[0];
            } else {
                throw std::runtime_error("missing " + offset_name);
            }
            if (offset != frames)
                throw std::runtime_error("voice cache offset does not match its frame count");
            const size_t single = (size_t)frames * heads * head_dim;
            std::vector<float> both(single * 2);
            read_tensor(info, both.data(), both.size() * sizeof(float));
            keys.insert(keys.end(), both.begin(), both.begin() + (ptrdiff_t)single);
            values.insert(values.end(), both.begin() + (ptrdiff_t)single, both.end());
        }
        fclose(f);
        ctx->prepared_voice_k = std::move(keys);
        ctx->prepared_voice_v = std::move(values);
        ctx->n_voice_frames = frames;
        ctx->voice_conditioning.clear();
        ctx->has_voice_state = true;
        ctx->has_prepared_voice_state = true;
        if (ctx->verbosity >= 1)
            fprintf(stderr, "pocket_tts: loaded prepared voice embedding '%s' (%d layers, %d frames)\n", path, layers,
                    frames);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "pocket_tts: failed to load voice embedding '%s': %s\n", path, e.what());
        return -1;
    }
}

void pocket_tts_clear_voice(struct pocket_tts_context* ctx) {
    if (!ctx)
        return;
    ctx->has_voice_state = false;
    ctx->has_prepared_voice_state = false;
    ctx->voice_conditioning.clear();
    ctx->prepared_voice_k.clear();
    ctx->prepared_voice_v.clear();
    ctx->n_voice_frames = 0;
}

void pocket_tts_set_temperature(struct pocket_tts_context* ctx, float temp) {
    if (ctx)
        ctx->params.temperature = temp;
}

void pocket_tts_set_seed(struct pocket_tts_context* ctx, uint64_t seed) {
    if (!ctx)
        return;
    ctx->params.seed = seed;
    if (seed != 0) {
        ctx->rng.seed((uint32_t)seed);
    }
}

int pocket_tts_sample_rate(struct pocket_tts_context* ctx) {
    if (!ctx)
        return 24000;
    return (int)ctx->model.mimi_hp.sample_rate;
}
