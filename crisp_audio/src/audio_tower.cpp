// audio_tower.cpp — crisp_audio implementation.
//
// Dialect dispatcher + first concrete implementation (qwen_omni).
//
// First dialect: CRISP_AUDIO_DIALECT_QWEN_OMNI
//   - 3× Conv2D (k=3 s=2 p=1) over the (n_mels, T) mel image with GELU
//   - conv_out: linear (480·F_out → d_model)
//   - sinusoidal positional embedding (max_pos × d_model, broadcast over chunks)
//   - n_layers × pre-LN encoder block (LayerNorm, MHA with biases, GELU FFN)
//   - ln_post → proj1 → GELU → proj2 → (n_frames, output_dim)
//
// Caller-tunable scalars (d_model, n_heads, n_layers, n_window, output_dim,
// n_mels, n_fft, hop_length, audio_max_pos) all come from the GGUF metadata
// under <meta_prefix>. Tensor names live under <tensor_prefix>.
//
// Lifted and parameterized from CrispASR's src/qwen3_asr.cpp audio tower
// (Stage 1 + Stage 2). Numerical equivalence is locked in by
// tests/test_qwen3_audio_tower.cpp.

#include "crisp_audio.h"

#include "core/gguf_loader.h"
#include "core/mel.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

// audio_tower.cpp is shared: CrispASR builds it standalone (no imatrix), and
// CrispEmbed builds it with its src/ on the include path (imatrix.h present) so
// a multimodal calibration run exercises the audio-tower tensors. Feature-detect
// so the SAME source compiles in both; keep the __has_include guard intact.
#if __has_include("imatrix.h")
#include "imatrix.h"
#define CRISP_AUDIO_HAS_IMATRIX 1
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "core/ggml_cpu_backend.h"
// CrispEmbed compiles this file with its own core/, which does not have these headers
#if __has_include("core/thread_object.h")
#include "core/thread_object.h"
#else
namespace core_tls {
template <typename T> struct object {
    T value;
    T& operator*() { return value; }
};
} // namespace core_tls
#endif
#if __has_include("core/cpu_packed_conv1d.h")
#include "cpu_conv_stem.h"
#include "core/env_gate.h"
#define CRISP_AUDIO_HAS_CPU_STEM 1
#else
#define CRISP_AUDIO_HAS_CPU_STEM 0
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

// ---------------------------------------------------------------------------
// Hyper-parameters (read from GGUF at load time)
// ---------------------------------------------------------------------------

struct hparams {
    // Mel preprocessor
    uint32_t sample_rate = 16000;
    uint32_t n_mels = 128;
    uint32_t n_fft = 400;
    uint32_t win_length = 400;
    uint32_t hop_length = 160;

    // Encoder
    uint32_t n_layers = 18;
    uint32_t d_model = 896;
    uint32_t n_heads = 14;
    uint32_t head_dim = 64;
    uint32_t ff_dim = 3584;
    uint32_t conv_ch = 480;
    uint32_t output_dim = 1024;
    uint32_t max_source_pos = 1500;

    // Chunking
    uint32_t n_window = 50;        // (full chunk = n_window * 2 mel frames)
    uint32_t n_window_infer = 800; // not used by Stage-2 encoder graph

    // Attention-mask shape:
    //   0 = full (all post-cnn frames attend to each other) — qwen3-asr's
    //       eager_attention_forward ignores cu_seqlens, so this matches HF.
    //   1 = windowed — encoder attention is block-diagonal across windows of
    //       (T_chunk_out * (n_window_infer / (n_window*2))) frames AND
    //       padding-frame keys are masked off. BidirLM-Omni uses this.
    uint32_t attn_window_mode = 0;
};

// ---------------------------------------------------------------------------
// Per-layer + tower tensor containers
// ---------------------------------------------------------------------------

struct layer_block {
    ggml_tensor *attn_norm_w = nullptr, *attn_norm_b = nullptr;
    ggml_tensor *attn_q_w = nullptr, *attn_q_b = nullptr;
    ggml_tensor *attn_k_w = nullptr, *attn_k_b = nullptr;
    ggml_tensor *attn_v_w = nullptr, *attn_v_b = nullptr;
    ggml_tensor *attn_out_w = nullptr, *attn_out_b = nullptr;
    ggml_tensor *ffn_norm_w = nullptr, *ffn_norm_b = nullptr;
    ggml_tensor *ffn_up_w = nullptr, *ffn_up_b = nullptr;
    ggml_tensor *ffn_down_w = nullptr, *ffn_down_b = nullptr;
};

struct tower {
    ggml_tensor *conv1_w = nullptr, *conv1_b = nullptr;
    ggml_tensor *conv2_w = nullptr, *conv2_b = nullptr;
    ggml_tensor *conv3_w = nullptr, *conv3_b = nullptr;
    ggml_tensor *conv_out_w = nullptr, *conv_out_b = nullptr;

    std::vector<layer_block> blocks;

    ggml_tensor *ln_post_w = nullptr, *ln_post_b = nullptr;
    ggml_tensor *proj1_w = nullptr, *proj1_b = nullptr;
    ggml_tensor *proj2_w = nullptr, *proj2_b = nullptr;

    // Optional — present in GGUFs that bake the WhisperFeatureExtractor
    // mel filterbank + Hann window into the model.
    ggml_tensor* mel_filters = nullptr;
    ggml_tensor* mel_window = nullptr;
};

constexpr float kLayerNormEps = 1e-5f;

} // namespace

// ---------------------------------------------------------------------------
// Public context — opaque to the C ABI
// ---------------------------------------------------------------------------

struct crisp_audio_context {
    crisp_audio_dialect dialect = CRISP_AUDIO_DIALECT_AUTO;

    hparams hp;
    tower w;
    std::vector<float> sin_pe; // (max_source_pos, d_model) row-major

    ggml_context* model_ctx = nullptr;
    ggml_backend_buffer_t model_buf = nullptr;
    core_gguf::tensor_map tensors; // alias tracks the per-repo map choice (see gguf_loader.h)

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;

    std::vector<uint8_t> compute_meta;

#if CRISP_AUDIO_HAS_CPU_STEM
    crisp_audio_stem::ConvStem cpu_stem; // the convolutions as one operation; no channels if not in use
#endif

    int n_threads = 4;
    int verbosity = 1;
};

// ---------------------------------------------------------------------------
// FFT — same Cooley-Tukey routine qwen3_asr.cpp uses, lifted unchanged.
// Handles n_fft=400 (= 2^4 * 25) by recursing down to a 25-point DFT.
// ---------------------------------------------------------------------------

namespace {

void crisp_audio_dft(const float* in, int N, float* out) {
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

void crisp_audio_fft_recursive(float* in, int N, float* out) {
    if (N == 1) {
        out[0] = in[0];
        out[1] = 0.0f;
        return;
    }
    int half_N = N / 2;
    if (N - half_N * 2 == 1) {
        crisp_audio_dft(in, N, out);
        return;
    }
    float* even = in + N;
    for (int i = 0; i < half_N; i++)
        even[i] = in[2 * i];
    float* even_fft = out + 2 * N;
    crisp_audio_fft_recursive(even, half_N, even_fft);
    float* odd = even;
    for (int i = 0; i < half_N; i++)
        odd[i] = in[2 * i + 1];
    float* odd_fft = even_fft + N;
    crisp_audio_fft_recursive(odd, half_N, odd_fft);
    for (int k = 0; k < half_N; k++) {
        float ang = -2.0f * (float)M_PI * (float)k / (float)N;
        float re = std::cos(ang);
        float im = std::sin(ang);
        float re_odd = odd_fft[2 * k];
        float im_odd = odd_fft[2 * k + 1];
        out[2 * k] = even_fft[2 * k] + re * re_odd - im * im_odd;
        out[2 * k + 1] = even_fft[2 * k + 1] + re * im_odd + im * re_odd;
        out[2 * (k + half_N)] = even_fft[2 * k] - re * re_odd + im * im_odd;
        out[2 * (k + half_N) + 1] = even_fft[2 * k + 1] - re * im_odd - im * re_odd;
    }
}

void crisp_audio_fft_wrapper(const float* in, int N, float* out) {
    static thread_local core_tls::object<std::vector<float>> tls_scratch_in;
    std::vector<float>& scratch_in = *tls_scratch_in;
    static thread_local core_tls::object<std::vector<float>> tls_scratch_out;
    std::vector<float>& scratch_out = *tls_scratch_out;
    if ((int)scratch_in.size() < 4 * N)
        scratch_in.assign((size_t)4 * N, 0.0f);
    if ((int)scratch_out.size() < 8 * N)
        scratch_out.assign((size_t)8 * N, 0.0f);
    std::memcpy(scratch_in.data(), in, (size_t)N * sizeof(float));
    crisp_audio_fft_recursive(scratch_in.data(), N, scratch_out.data());
    std::memcpy(out, scratch_out.data(), (size_t)(2 * N) * sizeof(float));
}

const char* default_or(const char* p, const char* d) {
    return (p && *p) ? p : d;
}

// ---------------------------------------------------------------------------
// Model loading — pull weights + hparams from the GGUF.
// ---------------------------------------------------------------------------

bool load_model(crisp_audio_context& ctx, const char* path, const crisp_audio_params& params) {
    const std::string tprefix = default_or(params.tensor_prefix, "audio.");
    const std::string mprefix = default_or(params.meta_prefix, "crisp_audio.");

    // ---- pass 1: hparams via metadata-only context ----
    {
        gguf_context* gctx = core_gguf::open_metadata(path);
        if (!gctx) {
            fprintf(stderr, "crisp_audio: cannot open %s\n", path);
            return false;
        }
        auto& hp = ctx.hp;
        // Pick the key prefix the file actually uses. We try the caller's
        // requested prefix first; if its canonical "d_model" key isn't
        // present we fall back to the qwen3-asr key layout so existing
        // qwen3-asr GGUFs work without re-conversion.
        std::string ap = mprefix; // audio-fields prefix
        std::string tp;           // top-level (sr/n_fft/etc.) prefix
        const std::string canonical_probe = mprefix + "d_model";
        if (gguf_find_key(gctx, canonical_probe.c_str()) < 0) {
            const std::string qwen_probe = "qwen3asr.audio.d_model";
            if (gguf_find_key(gctx, qwen_probe.c_str()) >= 0) {
                ap = "qwen3asr.audio.";
                tp = "qwen3asr.";
            } else {
                tp = mprefix; // both stay at requested prefix; defaults will apply
            }
        } else {
            tp = mprefix;
        }
        auto ua = [&](const char* k, uint32_t d) { return core_gguf::kv_u32(gctx, (ap + k).c_str(), d); };
        auto ut = [&](const char* k, uint32_t d) { return core_gguf::kv_u32(gctx, (tp + k).c_str(), d); };
        // Top-level audio config (sample rate / FFT / window).
        hp.sample_rate = ut("sample_rate", hp.sample_rate);
        hp.n_mels = ut("n_mels", hp.n_mels);
        hp.n_fft = ut("n_fft", hp.n_fft);
        hp.win_length = ut("win_length", hp.win_length);
        hp.hop_length = ut("hop_length", hp.hop_length);
        hp.n_window = ut("n_window", hp.n_window);
        hp.n_window_infer = ut("n_window_infer", hp.n_window_infer);
        hp.attn_window_mode = ua("attn_window_mode", hp.attn_window_mode);
        // Encoder hparams.
        hp.n_layers = ua("n_layers", hp.n_layers);
        hp.d_model = ua("d_model", hp.d_model);
        hp.n_heads = ua("n_heads", hp.n_heads);
        hp.head_dim = ua("head_dim", hp.head_dim);
        hp.ff_dim = ua("ff_dim", hp.ff_dim);
        hp.conv_ch = ua("conv_channels", hp.conv_ch);
        hp.max_source_pos = ua("max_source_pos", hp.max_source_pos);
        // qwen3-asr converter wrote `proj_dim`; BidirLM/crisp_audio writes
        // `output_dim`. Try both so the same loader works on both GGUF
        // dialects without forcing the user to re-run the converter.
        hp.output_dim = ua("output_dim", ua("proj_dim", hp.output_dim));
        core_gguf::free_metadata(gctx);
    }

    // ---- pass 2: weights via shared loader ----
    // Only this tower's tensors (<tensor_prefix>*). crisp_audio lives inside a
    // larger GGUF - qwen3-asr / Raon-Speech carry the whole LLM next to the
    // audio tower, and the host runtime loads that itself. load_weights() here
    // uploaded the entire file a second time: on a GPU backend a duplicate of
    // the LLM in VRAM (~5 GB for Raon-Speech-9B Q4_K).
    core_gguf::WeightLoad wl;
    struct Prefix {
        std::string p;
    } pre{tprefix};
    auto in_tower = [](const char* name, void* user) {
        const std::string& p = static_cast<Prefix*>(user)->p;
        return std::strncmp(name, p.c_str(), p.size()) == 0;
    };
    if (!core_gguf::load_weights_filtered(path, ctx.backend, in_tower, &pre, "crisp_audio", wl)) {
        return false;
    }
    ctx.model_ctx = wl.ctx;
    ctx.model_buf = wl.buf;
    ctx.tensors = std::move(wl.tensors);

    auto get = [&](const std::string& name) -> ggml_tensor* {
        auto it = ctx.tensors.find(name);
        return it != ctx.tensors.end() ? it->second : nullptr;
    };
    auto require = [&](const std::string& name) -> ggml_tensor* {
        auto t = get(name);
        if (!t) {
            fprintf(stderr, "crisp_audio: required tensor '%s' missing\n", name.c_str());
        }
        return t;
    };

    auto& w = ctx.w;
    w.conv1_w = require(tprefix + "conv.1.weight");
    w.conv1_b = require(tprefix + "conv.1.bias");
    w.conv2_w = require(tprefix + "conv.2.weight");
    w.conv2_b = require(tprefix + "conv.2.bias");
    w.conv3_w = require(tprefix + "conv.3.weight");
    w.conv3_b = require(tprefix + "conv.3.bias");
    w.conv_out_w = require(tprefix + "conv_out.weight");
    w.conv_out_b = get(tprefix + "conv_out.bias");
    w.ln_post_w = require(tprefix + "ln_post.weight");
    w.ln_post_b = require(tprefix + "ln_post.bias");
    w.proj1_w = require(tprefix + "proj1.weight");
    w.proj1_b = require(tprefix + "proj1.bias");
    w.proj2_w = require(tprefix + "proj2.weight");
    w.proj2_b = require(tprefix + "proj2.bias");
    w.mel_filters = get(tprefix + "mel_filters");
    w.mel_window = get(tprefix + "mel_window");

    if (!w.conv1_w || !w.conv2_w || !w.conv3_w || !w.conv_out_w || !w.ln_post_w || !w.proj1_w || !w.proj2_w) {
        return false;
    }

    w.blocks.resize(ctx.hp.n_layers);
    for (uint32_t i = 0; i < ctx.hp.n_layers; i++) {
        auto& b = w.blocks[i];
        char buf[160];
        auto rq = [&](const char* suf) {
            std::snprintf(buf, sizeof(buf), "%sblk.%u.%s", tprefix.c_str(), i, suf);
            return require(buf);
        };
        b.attn_norm_w = rq("attn_norm.weight");
        b.attn_norm_b = rq("attn_norm.bias");
        b.attn_q_w = rq("attn_q.weight");
        b.attn_q_b = rq("attn_q.bias");
        b.attn_k_w = rq("attn_k.weight");
        b.attn_k_b = rq("attn_k.bias");
        b.attn_v_w = rq("attn_v.weight");
        b.attn_v_b = rq("attn_v.bias");
        b.attn_out_w = rq("attn_out.weight");
        b.attn_out_b = rq("attn_out.bias");
        b.ffn_norm_w = rq("ffn_norm.weight");
        b.ffn_norm_b = rq("ffn_norm.bias");
        b.ffn_up_w = rq("ffn_up.weight");
        b.ffn_up_b = rq("ffn_up.bias");
        b.ffn_down_w = rq("ffn_down.weight");
        b.ffn_down_b = rq("ffn_down.bias");
        if (!b.attn_q_w)
            return false;
    }

#if CRISP_AUDIO_HAS_CPU_STEM
    // CRISP_AUDIO_CPU_STEM=0: the convolutions of ggml
    if (core_cpu_backend::is_cpu(ctx.backend) && !core_env::explicitly_off("CRISP_AUDIO_CPU_STEM"))
        ctx.cpu_stem.reset({w.conv1_w, w.conv2_w, w.conv3_w}, {w.conv1_b, w.conv2_b, w.conv3_b}, ctx.n_threads);
#endif

    // Precompute sinusoidal positional embedding (Whisper-style).
    {
        const int C = (int)ctx.hp.d_model;
        const int L = (int)ctx.hp.max_source_pos;
        const int half = C / 2;
        const float log_inc = std::log(10000.0f) / (float)(half - 1);
        std::vector<float> inv_t(half);
        for (int i = 0; i < half; i++)
            inv_t[i] = std::exp(-log_inc * (float)i);
        ctx.sin_pe.assign((size_t)L * C, 0.0f);
        for (int p = 0; p < L; p++) {
            float* row = ctx.sin_pe.data() + (size_t)p * C;
            for (int i = 0; i < half; i++) {
                float angle = (float)p * inv_t[i];
                row[i] = std::sin(angle);
                row[half + i] = std::cos(angle);
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Encoder graph builder — qwen_omni dialect
//
//   PCM mel (T_chunk × n_mels × num_chunks)
//     → 3× Conv2D s=2 + GELU
//     → flatten freq → conv_out linear → (d_model, T_chunk_out, num_chunks)
//     → + sinusoidal_pos (broadcast over chunks)
//     → reshape to (d_model, N_padded)
//     → N × pre-LN encoder block
//     → ln_post → proj1 → GELU → proj2
//     → (output_dim, N_padded)
// ---------------------------------------------------------------------------

// Block-diagonal windowed self-attention over the compacted sequence:
// uniform windows of `W` frames (the reference's cu_seqlens layout,
// window_aftercnn = T_chunk_out * n_window_infer / (n_window*2)) run as one
// BATCHED attention (no mask), the ragged tail (< W frames) as a second
// small unmasked attention, results concatenated. Memory is O(N·W) instead
// of the full-attention O(N²) — the enabler for unbounded-length input.
// Matches the FlashAttention-2 varlen semantics of the reference; the
// eager/SDPA reference path does full attention instead (mode 0 here).
static ggml_tensor* windowed_self_attn(ggml_context* g, ggml_tensor* Q, ggml_tensor* K, ggml_tensor* V, int d,
                                       int n_heads, int head_dim, int N_seq, int W, float attn_scale) {
    const int n_full = N_seq / W;
    const int rem = N_seq % W;

    auto attn_part = [&](ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, int T, int nb) -> ggml_tensor* {
        // inputs: (d, T*nb) slices → (hd, heads, T, nb) → (hd, T, heads, nb)
        q = ggml_reshape_4d(g, q, head_dim, n_heads, T, nb);
        k = ggml_reshape_4d(g, k, head_dim, n_heads, T, nb);
        v = ggml_reshape_4d(g, v, head_dim, n_heads, T, nb);
        q = ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3));
        k = ggml_cont(g, ggml_permute(g, k, 0, 2, 1, 3));
        v = ggml_cont(g, ggml_permute(g, v, 0, 2, 1, 3));
        ggml_tensor* scores = ggml_mul_mat(g, k, q); // (T, T, heads, nb)
        scores = ggml_soft_max_ext(g, scores, nullptr, attn_scale, 0.0f);
        ggml_tensor* v2 = ggml_cont(g, ggml_permute(g, v, 1, 0, 2, 3));
        ggml_tensor* o = ggml_mul_mat(g, v2, scores);     // (hd, T, heads, nb)
        o = ggml_cont(g, ggml_permute(g, o, 0, 2, 1, 3)); // (hd, heads, T, nb)
        return ggml_reshape_2d(g, o, d, T * nb);
    };

    ggml_tensor* body = nullptr;
    if (n_full > 0) {
        ggml_tensor* qb = ggml_view_2d(g, Q, d, n_full * W, Q->nb[1], 0);
        ggml_tensor* kb = ggml_view_2d(g, K, d, n_full * W, K->nb[1], 0);
        ggml_tensor* vb = ggml_view_2d(g, V, d, n_full * W, V->nb[1], 0);
        body = attn_part(ggml_cont(g, qb), ggml_cont(g, kb), ggml_cont(g, vb), W, n_full);
    }
    ggml_tensor* tail = nullptr;
    if (rem > 0) {
        const size_t off = (size_t)n_full * W;
        ggml_tensor* qt = ggml_view_2d(g, Q, d, rem, Q->nb[1], off * Q->nb[1]);
        ggml_tensor* kt = ggml_view_2d(g, K, d, rem, K->nb[1], off * K->nb[1]);
        ggml_tensor* vt = ggml_view_2d(g, V, d, rem, V->nb[1], off * V->nb[1]);
        tail = attn_part(ggml_cont(g, qt), ggml_cont(g, kt), ggml_cont(g, vt), rem, 1);
    }
    if (body && tail)
        return ggml_concat(g, body, tail, 1);
    return body ? body : tail;
}

ggml_cgraph* build_graph_qwen_omni(crisp_audio_context& ctx, int T_chunk, int num_chunks, int T_chunk_out_expected,
                                   int N_keep, int window_frames = 0) {
    const auto& hp = ctx.hp;
    const auto& w = ctx.w;
    const int n_mels = (int)hp.n_mels;
    const int d = (int)hp.d_model;
    const int n_heads = (int)hp.n_heads;
    const int head_dim = (int)hp.head_dim;

    ggml_init_params ip{
        ctx.compute_meta.size(),
        ctx.compute_meta.data(),
        /*no_alloc=*/true,
    };
    ggml_context* g = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(g, 16384, false);

    ggml_tensor* mel = ggml_new_tensor_4d(g, GGML_TYPE_F32, T_chunk, n_mels, 1, num_chunks);
    ggml_set_name(mel, "mel_batched");
    ggml_set_input(mel);

    ggml_tensor* pe_in = ggml_new_tensor_3d(g, GGML_TYPE_F32, d, T_chunk_out_expected, 1);
    ggml_set_name(pe_in, "pe_input");
    ggml_set_input(pe_in);

    const int N_padded = T_chunk_out_expected * num_chunks;
    // Reference contract (modeling_qwen3_asr.py: `padded_embed[padded_mask_after_cnn]`):
    // frames produced by the zero-padded tail of a partial trailing chunk are
    // REMOVED before the transformer blocks — the encoder attends over the
    // N_keep valid frames only. valid_idx selects them post-conv/PE.
    const int N_seq = (N_keep > 0 && N_keep < N_padded) ? N_keep : N_padded;
    // window_frames > 0 selects the block-diagonal windowed attention path
    // (no dense mask tensor at all — O(N·W) memory instead of O(N²)).
    ggml_tensor* mask_in = nullptr;
    if (window_frames <= 0) {
        mask_in = ggml_new_tensor_2d(g, GGML_TYPE_F32, N_seq, N_seq);
        ggml_set_name(mask_in, "attn_mask");
        ggml_set_input(mask_in);
    }

    auto bias_4d = [&](ggml_tensor* b) {
        return ggml_cast(g, ggml_reshape_4d(g, b, 1, 1, b->ne[0], 1), GGML_TYPE_F32);
    };

    ggml_tensor* cur = nullptr;
#if CRISP_AUDIO_HAS_CPU_STEM
    if (ctx.cpu_stem.channels > 0 && !getenv("CRISP_AUDIO_DUMP_STAGES")) {
        cur = crisp_audio_stem::apply(g, mel, ctx.cpu_stem);
        GGML_ASSERT(cur->ne[0] == w.conv_out_w->ne[0] && cur->ne[1] == T_chunk_out_expected);
    }
#endif
    if (!cur) {
        cur = ggml_conv_2d(g, w.conv1_w, mel, 2, 2, 1, 1, 1, 1);
        cur = ggml_add(g, cur, bias_4d(w.conv1_b));
        cur = ggml_gelu_erf(g, cur);
        if (getenv("CRISP_AUDIO_DUMP_STAGES")) {
            ggml_set_name(cur, "conv1_out");
            ggml_set_output(cur);
        }
        cur = ggml_conv_2d(g, w.conv2_w, cur, 2, 2, 1, 1, 1, 1);
        cur = ggml_add(g, cur, bias_4d(w.conv2_b));
        cur = ggml_gelu_erf(g, cur);
        if (getenv("CRISP_AUDIO_DUMP_STAGES")) {
            ggml_set_name(cur, "conv2_out");
            ggml_set_output(cur);
        }
        cur = ggml_conv_2d(g, w.conv3_w, cur, 2, 2, 1, 1, 1, 1);
        cur = ggml_add(g, cur, bias_4d(w.conv3_b));
        cur = ggml_gelu_erf(g, cur);
        if (getenv("CRISP_AUDIO_DUMP_STAGES")) {
            ggml_set_name(cur, "conv3_out");
            ggml_set_output(cur);
        }

        const int T_out = (int)cur->ne[0];
        const int F_out = (int)cur->ne[1];
        const int C_out = (int)cur->ne[2];
        GGML_ASSERT(T_out == T_chunk_out_expected);
        GGML_ASSERT(C_out == (int)hp.conv_ch);

        cur = ggml_cont(g, ggml_permute(g, cur, 2, 0, 1, 3));
        cur = ggml_reshape_3d(g, cur, F_out * C_out, T_out, num_chunks);
    }
    cur = ggml_mul_mat(g, w.conv_out_w, cur);
    if (w.conv_out_b)
        cur = ggml_add(g, cur, w.conv_out_b);

    cur = ggml_add(g, cur, pe_in);

    cur = ggml_cont(g, cur);
    cur = ggml_reshape_2d(g, cur, d, N_padded);

    if (N_seq < N_padded) {
        ggml_tensor* valid_idx = ggml_new_tensor_1d(g, GGML_TYPE_I32, N_seq);
        ggml_set_name(valid_idx, "valid_idx");
        ggml_set_input(valid_idx);
        cur = ggml_get_rows(g, cur, valid_idx); // (d, N_seq)
    }

    if (getenv("CRISP_AUDIO_DUMP_STAGES")) {
        ggml_set_name(cur, "encoder_input");
        ggml_set_output(cur);
    }
    const float attn_scale = 1.0f / std::sqrt((float)head_dim);
    for (uint32_t il = 0; il < hp.n_layers; il++) {
        const auto& b = w.blocks[il];
        ggml_tensor* residual = cur;

        ggml_tensor* x = ggml_norm(g, cur, kLayerNormEps);
        x = ggml_mul(g, x, b.attn_norm_w);
        x = ggml_add(g, x, b.attn_norm_b);

        ggml_tensor* Q = ggml_add(g, ggml_mul_mat(g, b.attn_q_w, x), b.attn_q_b);
        ggml_tensor* K = ggml_add(g, ggml_mul_mat(g, b.attn_k_w, x), b.attn_k_b);
        ggml_tensor* V = ggml_add(g, ggml_mul_mat(g, b.attn_v_w, x), b.attn_v_b);

        ggml_tensor* attn;
        if (window_frames > 0) {
            attn = windowed_self_attn(g, Q, K, V, d, n_heads, head_dim, N_seq, window_frames, attn_scale);
        } else {
            Q = ggml_reshape_3d(g, Q, head_dim, n_heads, N_seq);
            K = ggml_reshape_3d(g, K, head_dim, n_heads, N_seq);
            V = ggml_reshape_3d(g, V, head_dim, n_heads, N_seq);
            Q = ggml_cont(g, ggml_permute(g, Q, 0, 2, 1, 3));
            K = ggml_cont(g, ggml_permute(g, K, 0, 2, 1, 3));
            V = ggml_cont(g, ggml_permute(g, V, 0, 2, 1, 3));

            ggml_tensor* scores = ggml_mul_mat(g, K, Q);
            scores = ggml_add(g, scores, mask_in);
            scores = ggml_soft_max_ext(g, scores, nullptr, attn_scale, 0.0f);

            ggml_tensor* V2 = ggml_cont(g, ggml_permute(g, V, 1, 0, 2, 3));
            attn = ggml_mul_mat(g, V2, scores);
            attn = ggml_cont(g, ggml_permute(g, attn, 0, 2, 1, 3));
            attn = ggml_reshape_2d(g, attn, d, N_seq);
        }

        attn = ggml_add(g, ggml_mul_mat(g, b.attn_out_w, attn), b.attn_out_b);
        cur = ggml_add(g, residual, attn);

        residual = cur;
        x = ggml_norm(g, cur, kLayerNormEps);
        x = ggml_mul(g, x, b.ffn_norm_w);
        x = ggml_add(g, x, b.ffn_norm_b);
        x = ggml_add(g, ggml_mul_mat(g, b.ffn_up_w, x), b.ffn_up_b);
        x = ggml_gelu_erf(g, x);
        x = ggml_add(g, ggml_mul_mat(g, b.ffn_down_w, x), b.ffn_down_b);
        cur = ggml_add(g, residual, x);

        // Diff-harness stage capture (CRISP_AUDIO_DUMP_STAGES=<dir>): name
        // per-block outputs and pin them so the scheduler doesn't reuse
        // their buffers. CPU-only diagnostic — set_output snapshots are
        // unreliable on the Metal sched.
        if (getenv("CRISP_AUDIO_DUMP_STAGES")) {
            char nm[32];
            snprintf(nm, sizeof(nm), "enc_blk%02u_out", il);
            ggml_set_name(cur, nm);
            ggml_set_output(cur);
        }
    }

    {
        ggml_tensor* x = ggml_norm(g, cur, kLayerNormEps);
        x = ggml_mul(g, x, w.ln_post_w);
        x = ggml_add(g, x, w.ln_post_b);
        cur = x;
    }
    if (getenv("CRISP_AUDIO_DUMP_STAGES")) {
        ggml_set_name(cur, "ln_post_out");
        ggml_set_output(cur);
    }
    cur = ggml_add(g, ggml_mul_mat(g, w.proj1_w, cur), w.proj1_b);
    if (getenv("CRISP_AUDIO_DUMP_STAGES")) {
        ggml_set_name(cur, "proj1_out");
        ggml_set_output(cur);
    }
    cur = ggml_gelu_erf(g, cur);
    cur = ggml_add(g, ggml_mul_mat(g, w.proj2_w, cur), w.proj2_b);

    ggml_set_name(cur, "encoder_out");
    ggml_build_forward_expand(gf, cur);
    ggml_free(g);
    return gf;
}

} // namespace

// ===========================================================================
// Public C API
// ===========================================================================

extern "C" {

struct crisp_audio_params crisp_audio_params_default(void) {
    struct crisp_audio_params p {};
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = true;
    p.tensor_prefix = nullptr;
    p.meta_prefix = nullptr;
    p.dialect = CRISP_AUDIO_DIALECT_AUTO;
    return p;
}

struct crisp_audio_context* crisp_audio_init_from_file(const char* gguf_path, const struct crisp_audio_params* params) {
    if (!gguf_path)
        return nullptr;
    crisp_audio_params eff = params ? *params : crisp_audio_params_default();

    auto* ctx = new crisp_audio_context();
    ctx->n_threads = eff.n_threads;
    ctx->verbosity = eff.verbosity;
    ctx->dialect = (eff.dialect == CRISP_AUDIO_DIALECT_AUTO) ? CRISP_AUDIO_DIALECT_QWEN_OMNI : eff.dialect;

    // Backend selection — GPU if requested + available, fall back to CPU.
    ctx->backend = nullptr;
    if (eff.use_gpu) {
        ggml_backend_dev_t gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gdev)
            ctx->backend = ggml_backend_dev_init(gdev, nullptr);
    }
    if (!ctx->backend) {
        ctx->backend = core_cpu_backend::init();
    }
    ctx->backend_cpu = core_cpu_backend::is_cpu(ctx->backend) ? nullptr : core_cpu_backend::init();
    if (ctx->backend_cpu) {
        core_cpu_backend::set_n_threads(ctx->backend_cpu, ctx->n_threads);
    } else {
        core_cpu_backend::set_n_threads(ctx->backend, ctx->n_threads);
    }

    if (!load_model(*ctx, gguf_path, eff)) {
        crisp_audio_free(ctx);
        return nullptr;
    }

    // Sized to match qwen3_asr's pattern (ggml metadata, not actual data —
    // graph holds ~290 ops for an 18-layer encoder, ~390 for 24 layers, so
    // 16384 is comfortable headroom).
    constexpr int kGraphCapacity = 16384;
    ctx->compute_meta.resize(ggml_tensor_overhead() * kGraphCapacity +
                             ggml_graph_overhead_custom(kGraphCapacity, false));

    std::vector<ggml_backend_t> backends;
    backends.push_back(ctx->backend);
    if (ctx->backend_cpu)
        backends.push_back(ctx->backend_cpu);
    // op_offload=false to match qwen3_asr's behavior — keeps each tensor
    // on its assigned backend rather than letting the scheduler migrate.
    ctx->sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), kGraphCapacity, false, false);

#ifdef CRISP_AUDIO_HAS_IMATRIX
    crispembed_imatrix_install(ctx->sched); // no-op unless CRISPEMBED_IMATRIX_OUT is set
#endif

    if (ctx->verbosity >= 1) {
        fprintf(stderr,
                "crisp_audio: loaded dialect=qwen_omni d_model=%u layers=%u "
                "heads=%u head_dim=%u output_dim=%u n_mels=%u n_window=%u\n",
                ctx->hp.d_model, ctx->hp.n_layers, ctx->hp.n_heads, ctx->hp.head_dim, ctx->hp.output_dim,
                ctx->hp.n_mels, ctx->hp.n_window);
    }
    return ctx;
}

void crisp_audio_free(struct crisp_audio_context* ctx) {
    if (!ctx)
        return;
#ifdef CRISP_AUDIO_HAS_IMATRIX
    crispembed_imatrix_flush(); // one-shot binaries exit past atexit
#endif
    if (ctx->sched)
        ggml_backend_sched_free(ctx->sched);
    // model_buf came from core_gguf::load_weights, so on a device advertising
    // buffer_from_host_ptr it is a view onto a host mmap the backend does not
    // own. ggml_backend_buffer_free() alone would leave the weight file mapped
    // for the life of the process. The release entry point takes the loader's
    // side-map entry and unmaps; it no-ops on a null handle and nulls ours.
    core_gguf::release_weight_buffer(ctx->model_buf);
    if (ctx->model_ctx)
        ggml_free(ctx->model_ctx);
    if (ctx->backend_cpu)
        ggml_backend_free(ctx->backend_cpu);
    if (ctx->backend)
        ggml_backend_free(ctx->backend);
    delete ctx;
}

// Dequant-safe host read: mel_filters is a 2-D tensor, so on a quantized GGUF it
// is stored Q8_0/Q4_K and a raw n*sizeof(float) ggml_backend_tensor_get overruns
// ggml_nbytes → out-of-bounds abort (audio crashed on ANY quantized model). Read
// the raw block and dequantize via type-traits instead.
static void mel_read_f32(ggml_tensor* t, std::vector<float>& out) {
    const int64_t n = ggml_nelements(t);
    out.resize((size_t)n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, (size_t)n * sizeof(float));
        return;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t*)raw.data(), out.data(), n);
    } else {
        const auto* tt = ggml_get_type_traits(t->type);
        tt->to_float(raw.data(), out.data(), n);
    }
}

float* crisp_audio_compute_mel(struct crisp_audio_context* ctx, const float* samples, int n_samples, int* out_n_mels,
                               int* out_T_mel) {
    if (!ctx || !samples || n_samples <= 0)
        return nullptr;
    const auto& hp = ctx->hp;
    if (!ctx->w.mel_filters || !ctx->w.mel_window) {
        fprintf(stderr, "crisp_audio: GGUF missing mel_filters / mel_window — "
                        "regenerate the GGUF with the converter that bakes them in\n");
        return nullptr;
    }

    const int n_fft = (int)hp.n_fft;
    const int hop = (int)hp.hop_length;
    const int n_mels = (int)hp.n_mels;
    const int n_freqs = n_fft / 2 + 1;

    std::vector<float> hann, filt;
    mel_read_f32(ctx->w.mel_window, hann);  // 1-D (usually F32) — safe either way
    mel_read_f32(ctx->w.mel_filters, filt); // 2-D — quantized on q4_k/q8_0 GGUFs

    core_mel::Params p;
    p.n_fft = n_fft;
    p.hop_length = hop;
    p.win_length = n_fft;
    p.n_mels = n_mels;
    p.log_base = core_mel::LogBase::Log10;
    p.log_guard = core_mel::LogGuard::MaxClip;
    p.norm = core_mel::Normalization::GlobalClipMax;
    p.layout = core_mel::Layout::MelsTime;
    p.fb_layout = core_mel::FbLayout::FreqsMels;
    p.matmul = core_mel::MatmulPrecision::Double;
    p.log_eps = 1e-10f;
    p.center_pad = true;
    p.center_pad_reflect = true; // torch.stft / WhisperFeatureExtractor: pad_mode="reflect"
    p.drop_last_frame = true;

    int T_ret = 0;
    auto mel = core_mel::compute(samples, n_samples, hann.data(), n_fft, filt.data(), n_freqs, crisp_audio_fft_wrapper,
                                 p, T_ret);
    if (mel.empty())
        return nullptr;

    if (out_n_mels)
        *out_n_mels = n_mels;
    if (out_T_mel)
        *out_T_mel = T_ret;
    float* result = (float*)std::malloc(mel.size() * sizeof(float));
    std::memcpy(result, mel.data(), mel.size() * sizeof(float));
    return result;
}

float* crisp_audio_encode(struct crisp_audio_context* ctx, const float* mel_features, int n_mels, int T_mel,
                          int* out_n_frames, int* out_dim) {
    if (!ctx || !mel_features)
        return nullptr;
    const auto& hp = ctx->hp;
    if (n_mels != (int)hp.n_mels) {
        fprintf(stderr, "crisp_audio: mel mismatch (%d vs %d)\n", n_mels, (int)hp.n_mels);
        return nullptr;
    }

    const int chunk_T = (int)hp.n_window * 2;
    const int num_chunks = (T_mel + chunk_T - 1) / chunk_T;
    auto conv_out_len = [](int in_len) { return (in_len + 2 - 3) / 2 + 1; };
    const int T_chunk_out = conv_out_len(conv_out_len(conv_out_len(chunk_T)));
    const int N_padded = T_chunk_out * num_chunks;

    std::vector<float> mel_padded((size_t)chunk_T * n_mels * num_chunks, 0.0f);
    for (int chunk = 0; chunk < num_chunks; chunk++) {
        const int t_start = chunk * chunk_T;
        const int t_end = std::min(t_start + chunk_T, T_mel);
        const int t_len = t_end - t_start;
        for (int f = 0; f < n_mels; f++) {
            for (int t = 0; t < t_len; t++) {
                mel_padded[(size_t)t + chunk_T * ((size_t)f + n_mels * (size_t)chunk)] =
                    mel_features[(size_t)f * T_mel + (size_t)(t_start + t)];
            }
        }
    }

    // Valid (non-padding) post-cnn frames per chunk. Only the trailing
    // partial chunk (T_mel % chunk_T != 0) produces fewer than T_chunk_out.
    // Reference contract (modeling_qwen3_asr.py `padded_embed[padded_mask_after_cnn]`
    // + processor `_get_feat_extract_output_lengths`): padding frames are
    // REMOVED before the transformer blocks, so N returned to the caller is
    // sum(valid_per_chunk) — the same count the prompt's <|audio_pad|>
    // expansion uses. CRISP_AUDIO_KEEP_PAD_FRAMES=1 restores the legacy
    // keep-all-frames behaviour (A/B gate).
    std::vector<int> valid_per_chunk(num_chunks);
    int N_valid = 0;
    for (int c = 0; c < num_chunks; c++) {
        const int t_len = std::min(chunk_T, T_mel - c * chunk_T);
        valid_per_chunk[c] = conv_out_len(conv_out_len(conv_out_len(t_len)));
        N_valid += valid_per_chunk[c];
    }
    const bool keep_pad_frames = [] {
        const char* e = getenv("CRISP_AUDIO_KEEP_PAD_FRAMES");
        return e && atoi(e) != 0;
    }();
    // The legacy gate only exists for mode-0 A/B; mode-1's window mask below
    // assumes the compacted (pad-free) sequence.
    if (keep_pad_frames && hp.attn_window_mode == 0)
        N_valid = N_padded;
    const int N_seq = N_valid;

    std::vector<int32_t> valid_idx;
    if (N_seq < N_padded) {
        valid_idx.reserve(N_seq);
        for (int c = 0; c < num_chunks; c++)
            for (int f = 0; f < valid_per_chunk[c]; f++)
                valid_idx.push_back(c * T_chunk_out + f);
    }

    // CRISP_AUDIO_WINDOWED_ATTN=1: block-diagonal windowed attention over
    // n_window_infer windows (the reference's FlashAttention-2 varlen
    // semantics; O(N·W) memory — the long-audio enabler). Default stays the
    // dense full-attention graph, which matches the reference's eager/SDPA
    // CPU path. A/B gate per the perf-change rule.
    const bool windowed_attn = [&] {
        const char* e = getenv("CRISP_AUDIO_WINDOWED_ATTN");
        return e && atoi(e) != 0 && hp.attn_window_mode == 0 && hp.n_window > 0;
    }();
    const int window_frames =
        windowed_attn ? std::max(1, (int)(hp.n_window_infer / (hp.n_window * 2))) * T_chunk_out : 0;

    std::vector<float> mask;
    if (!windowed_attn)
        mask.assign((size_t)N_seq * N_seq, 0.0f);
    if (hp.attn_window_mode == 1) {
        // Windowed mask: block-diagonal over inference windows of
        // `chunks_per_window * T_chunk_out` post-cnn frames. Padding frames
        // are already removed from the sequence, so the window id of frame i
        // in the compacted sequence is simply i / window_aftercnn — matching
        // the reference's cu_seqlens construction over aftercnn_lens.
        const float kNegInf = -std::numeric_limits<float>::infinity();
        const int chunks_per_window = (hp.n_window > 0) ? std::max(1, (int)(hp.n_window_infer / (hp.n_window * 2))) : 1;
        const int window_aftercnn = chunks_per_window * T_chunk_out;
        for (int i = 0; i < N_seq; i++) {
            const int wi = i / window_aftercnn;
            for (int j = 0; j < N_seq; j++) {
                if (j / window_aftercnn != wi)
                    mask[(size_t)i * N_seq + j] = kNegInf;
            }
        }
    }

    ggml_cgraph* gf = build_graph_qwen_omni(*ctx, chunk_T, num_chunks, T_chunk_out, N_seq, window_frames);
    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        fprintf(stderr, "crisp_audio: failed to alloc encoder graph\n");
        return nullptr;
    }

    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "mel_batched"), mel_padded.data(), 0,
                            mel_padded.size() * sizeof(float));

    {
        const int d = (int)hp.d_model;
        std::vector<float> pe_buf((size_t)d * T_chunk_out);
        std::memcpy(pe_buf.data(), ctx->sin_pe.data(), pe_buf.size() * sizeof(float));
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "pe_input"), pe_buf.data(), 0, pe_buf.size() * sizeof(float));
    }

    if (!valid_idx.empty()) {
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "valid_idx"), valid_idx.data(), 0,
                                valid_idx.size() * sizeof(int32_t));
    }

    if (!windowed_attn)
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "attn_mask"), mask.data(), 0, mask.size() * sizeof(float));

    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "crisp_audio: graph compute failed\n");
        return nullptr;
    }

    // Diff-harness stage dump: write every captured intermediate as raw F32
    // ("<dir>/<name>.f32") for tools/diff comparison. CPU-only diagnostic.
    if (const char* dump_dir = getenv("CRISP_AUDIO_DUMP_STAGES")) {
        std::vector<std::string> names = {"conv1_out",   "conv2_out", "conv3_out",  "encoder_input",
                                          "ln_post_out", "proj1_out", "encoder_out"};
        for (uint32_t il = 0; il < hp.n_layers; il++) {
            char nm[32];
            snprintf(nm, sizeof(nm), "enc_blk%02u_out", il);
            names.push_back(nm);
        }
        for (const auto& nm : names) {
            ggml_tensor* t = ggml_graph_get_tensor(gf, nm.c_str());
            if (!t)
                continue;
            std::vector<float> buf(ggml_nelements(t));
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
            const std::string path = std::string(dump_dir) + "/" + nm + ".f32";
            if (FILE* f = fopen(path.c_str(), "wb")) {
                fwrite(buf.data(), sizeof(float), buf.size(), f);
                fclose(f);
            }
        }
    }

    ggml_tensor* out = ggml_graph_get_tensor(gf, "encoder_out");
    if (!out)
        return nullptr;
    const int pdim = (int)out->ne[0];
    const int N = (int)out->ne[1];
    if (out_n_frames)
        *out_n_frames = N;
    if (out_dim)
        *out_dim = pdim;

    const size_t total = (size_t)pdim * N;
    float* result = (float*)std::malloc(total * sizeof(float));
    ggml_backend_tensor_get(out, result, 0, total * sizeof(float));
    return result;
}

int crisp_audio_d_model(struct crisp_audio_context* ctx) {
    return ctx ? (int)ctx->hp.d_model : 0;
}
int crisp_audio_output_dim(struct crisp_audio_context* ctx) {
    return ctx ? (int)ctx->hp.output_dim : 0;
}
int crisp_audio_n_layers(struct crisp_audio_context* ctx) {
    return ctx ? (int)ctx->hp.n_layers : 0;
}
int crisp_audio_n_window(struct crisp_audio_context* ctx) {
    return ctx ? (int)ctx->hp.n_window : 0;
}
enum crisp_audio_dialect crisp_audio_dialect_of(struct crisp_audio_context* ctx) {
    return ctx ? ctx->dialect : CRISP_AUDIO_DIALECT_AUTO;
}

} // extern "C"
