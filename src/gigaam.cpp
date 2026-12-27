// gigaam.cpp — ai-sage/GigaAM-v3, GigaAM-v4 and GigaAM-Multilingual-v2 ggml runtime
//
// v3: rotary Conformer encoder + CTC or RNN-Transducer head (Russian).
// v4: Zapformer encoder + the same CTC / RNN-T heads (Russian + English);
//     see the "GigaAM-v4: Zapformer encoder" section below. The GGUF says
//     which with `gigaam.encoder_type`; the mel and the heads are shared.
// Multilingual-v2: the Zapformer with a language input (21 languages, RNN-T);
//     same section, plus "Language hints" for the hint parser.
//
// The blueprint is `modeling_gigaam.py` in the HF snapshot (trust_remote_code),
// which is the code that actually runs the model — every decision below is
// traced to it.
//
// Shape of the pipeline:
//
//   log-mel      torchaudio MelSpectrogram(n_mels=64, n_fft=win=320, hop=160,
//                center=False, power=2, htk, norm=None) → log(clamp(x, 1e-9)).
//                NO per-feature z-norm and NO pre-emphasis (unlike the NeMo
//                family). The Hann window and the mel filterbank are copied
//                out of the checkpoint by the converter rather than rebuilt.
//
//   pre-encode   StridingSubsampling(subsampling='conv1d'): two
//                Conv1d(k=5, stride=2, padding=2) + ReLU stages
//                (64→768, 768→768), 4× time downsample. Not NeMo's
//                dw_striding Conv2d stack, so core_conformer::build_pre_encode
//                does not apply.
//
//   16 blocks    FFN1(½) → rotary MHA → conv(dw k=5 + LayerNorm) → FFN2(½)
//                → LayerNorm. The FFN / conv / macaron halves are the same
//                shape as every other Conformer we ship, so the weights live
//                in core_conformer::BlockWeights; only the attention differs
//                and that is why this file has its own block builder rather
//                than calling core_conformer::build_block (which is rel-pos).
//
//   head         CTC: Conv1d(768→C, k=1) + log_softmax + greedy collapse.
//                RNN-T: Embedding(C, 320) + 1-layer LSTM(320) predictor,
//                joint enc(768→320)+pred(320→320) → ReLU → Linear(320→C).
//
// ── The two attention quirks, spelled out ─────────────────────────────────
//
// RotaryPositionMultiHeadAttention.forward calls apply_rotary_pos_emb on
// `query`/`key` BEFORE forward_qkv runs the linear projections, and the
// caller passes `x, x, x`. So the rotation lands on the layer INPUT viewed
// as (T, B, n_heads, head_dim), and the projections consume the ROTATED
// tensor:
//
//     Q = Wq · RoPE(x)      K = Wk · RoPE(x)      V = Wv · x
//
// V is projected from the UNROTATED input. Rotating V, or rotating Q/K after
// projection (the usual arrangement), both give a different model.
//
// And RotaryPositionalEmbedding is constructed as
// `RotaryPositionalEmbedding(d_model // n_heads, pos_emb_max_len)` against
// `PositionalEncoding.__init__(self, dim, base)` — so the rotary base is
// pos_emb_max_len = 5000, NOT the customary 10000. The converter records it
// as `gigaam.rope_base` so the value is not re-derived here.
//
// rtt_half is the NEOX / rotate_half pairing (i, i + n_dims/2) over
// head_dim = 48, which is exactly ggml's GGML_ROPE_TYPE_NEOX.
//
// Batch is always 1 here, and the blueprint builds `att_mask` only when
// `audio_signal.shape[0] > 1` — so full unmasked attention is correct, and
// the conv module's pad_mask is a no-op (masked_fill with an all-false mask).

#include "gigaam.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#if defined(GGML_USE_METAL)
#include "ggml-metal.h"
#endif
#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif
#include "gguf.h"

#include "core/crispasr_env.h"
#include "core/fastconformer.h" // BlockWeights / BlockParams containers
#include "core/fft.h"
#include "core/gguf_loader.h"
#include "core/gpu_backend_pref.h"
#include "core/mel.h"
#include "core/packed_linear.h"
#include "core/parallel_for.h"

#if defined(HAVE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "core/ggml_cpu_backend.h"

// ===========================================================================
// Env gates
// ===========================================================================

static bool gigaam_bench_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = crispasr_env::get("CRISPASR_GIGAAM_BENCH");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

static bool gigaam_debug_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = crispasr_env::get("CRISPASR_GIGAAM_DEBUG");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

// Flash attention in the encoder. Manual QK^T + soft_max_ext + V is the
// default because it is the path the per-stage diff was validated on; flash
// is bit-different (different accumulation order) and needs its own A/B
// before it can become the default. `use_flash` in the context params turns
// it on too.
static bool gigaam_flash_gate() {
    static int v = -1;
    if (v < 0) {
        const char* e = crispasr_env::get("CRISPASR_GIGAAM_FLASH");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

// Plain scalar loops for the LSTM / joint / CTC head instead of the SIMD
// kernels (or cblas on Accelerate). The SIMD kernels give the same bits, so
// this is an A/B switch for the kernels themselves.
static bool gigaam_force_scalar() {
    static int v = -1;
    if (v < 0)
        v = (crispasr_env::get("CRISPASR_GIGAAM_FORCE_SCALAR") != nullptr) ? 1 : 0;
    return v != 0;
}

struct gigaam_bench_stage {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit gigaam_bench_stage(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~gigaam_bench_stage() {
        if (!gigaam_bench_enabled())
            return;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "  gigaam_bench: %-22s %.2f ms\n", name, ms);
    }
};

// ===========================================================================
// Hyper-parameters
// ===========================================================================

struct gigaam_hparams {
    uint32_t sample_rate = 16000;
    uint32_t n_mels = 64;
    uint32_t n_fft = 320;
    uint32_t win_length = 320;
    uint32_t hop_length = 160;
    uint32_t d_model = 768;
    uint32_t n_layers = 16;
    uint32_t n_heads = 16;
    uint32_t head_dim = 48;
    uint32_t ff_dim = 3072;
    uint32_t subsampling_factor = 4;
    uint32_t subs_kernel = 5;
    uint32_t conv_kernel = 5;
    float rope_base = 5000.0f;
    uint32_t num_classes = 1025; // includes blank
    uint32_t blank_id = 1024;
    uint32_t vocab_size = 1024;
    uint32_t frame_dur_cs = 4;
    bool is_rnnt = true;
    bool is_spm = true;
    uint32_t pred_hidden = 320;
    uint32_t joint_hidden = 320;

    // GigaAM-v4 (gigaam.encoder_type = "zapformer"). n_layers then counts the
    // stacks, which is the granularity of gigaam_run_encoder_dump().
    bool zapformer = false;
    std::vector<int> zap_frontend_channels; // 3 convolutions
    float zap_norm_eps = 1e-6f;
    // `gigaam.zap.activation`: false = SiLU (v4, and every GGUF without the
    // key), true = the shifted Swish pair of Multilingual-v2.
    bool zap_swish = false;

    // RNNTGreedyDecoding(max_symbols_per_step): 10 for v3 / v4, 3 for
    // Multilingual-v2 (`gigaam.max_symbols`).
    uint32_t max_symbols = 10;

    // Multilingual-v2 language conditioning: the checkpoint's language codes
    // (slot i + 1; slot 0 is "auto") and the default hint. Empty = the model
    // has no language input.
    std::vector<std::string> lang_codes;
    std::string lang_default = "auto";
};

// ===========================================================================
// Weights
// ===========================================================================

struct gigaam_pre_encode {
    ggml_tensor *conv0_w = nullptr, *conv0_b = nullptr; // (K, 64, 768)
    ggml_tensor *conv1_w = nullptr, *conv1_b = nullptr; // (K, 768, 768)
};

struct gigaam_enc_layer : core_conformer::BlockWeights {};

// ---- GigaAM-v4 (Zapformer) weights ----

struct gigaam_zap_frontend {
    ggml_tensor *conv1_w = nullptr, *conv1_b = nullptr; // (3, 3, 1, c1)
    ggml_tensor *conv2_w = nullptr, *conv2_b = nullptr; // (3, 3, c1, c2)
    ggml_tensor *conv3_w = nullptr, *conv3_b = nullptr; // (3, 3, c2, c3)
    ggml_tensor *dw_w = nullptr, *dw_b = nullptr;       // ConvNeXt depthwise (3, 3, 1, c3)
    ggml_tensor *pw1_w = nullptr, *pw1_b = nullptr;     // ConvNeXt 1x1 (c3, 3*c3)
    ggml_tensor *pw2_w = nullptr, *pw2_b = nullptr;     // ConvNeXt 1x1 (3*c3, c3)
    ggml_tensor *out_w = nullptr, *out_b = nullptr;     // (c3 * mel_bins, d_model)
};

struct gigaam_zap_layer {
    ggml_tensor *ff1_in_w = nullptr, *ff1_in_b = nullptr, *ff1_out_w = nullptr, *ff1_out_b = nullptr;
    ggml_tensor* attn_norm_w = nullptr;
    ggml_tensor *qk_w = nullptr, *qk_b = nullptr; // d -> 2 * heads * qdim
    ggml_tensor *vg_w = nullptr, *vg_b = nullptr; // d -> 3 * heads * vdim (value, input gate, output gate)
    ggml_tensor *attn_out_w = nullptr, *attn_out_b = nullptr;
    // convolution module and FF2 — absent in stacks with conv kernel 0
    ggml_tensor *conv_in_w = nullptr, *conv_in_b = nullptr;
    ggml_tensor *conv_dw_w = nullptr, *conv_dw_b = nullptr; // (K, d) F32
    ggml_tensor* conv_mean_w = nullptr;
    ggml_tensor *conv_out_w = nullptr, *conv_out_b = nullptr;
    ggml_tensor *ff2_in_w = nullptr, *ff2_in_b = nullptr, *ff2_out_w = nullptr, *ff2_out_b = nullptr;
    ggml_tensor* norm_w = nullptr;
    // Multilingual-v2: FiLM projection after this layer (embedding -> 2 * dim), or nullptr
    ggml_tensor *film_w = nullptr, *film_b = nullptr;
};

struct gigaam_zap_stack {
    int ds = 1; // frames concatenated before the stack (downsampling_factor)
    int dim = 0, n_heads = 0, qdim = 0, vdim = 0, ff_mult = 4, conv_kernel = 0;
    float proj_scale = 1.0f;            // OrthogonalLinear: in^-0.5 / weight_rms
    float input_scale = 1.0f;           // read from the GGUF at load
    std::vector<float> residual_scales; // n_layers + 1
    ggml_tensor* proj_w = nullptr;      // (ds * d_model) -> dim
    ggml_tensor* proj_t_w = nullptr;    // the same matrix transposed: dim -> (ds * d_model)
    std::vector<gigaam_zap_layer> layers;
};

struct gigaam_head {
    // CTC
    ggml_tensor *ctc_w = nullptr, *ctc_b = nullptr;
    // RNN-T predictor
    ggml_tensor* embed_w = nullptr;
    ggml_tensor *lstm_w_ih = nullptr, *lstm_w_hh = nullptr;
    ggml_tensor *lstm_b_ih = nullptr, *lstm_b_hh = nullptr;
    // RNN-T joint
    ggml_tensor *joint_enc_w = nullptr, *joint_enc_b = nullptr;
    ggml_tensor *joint_pred_w = nullptr, *joint_pred_b = nullptr;
    ggml_tensor *joint_out_w = nullptr, *joint_out_b = nullptr;
};

// Host copies of the decode-path weights. The transducer steps are tiny
// per-token GEMVs (see the "per-step GPU dispatch is launch-bound" note in
// the dev guide), so they run on the CPU, not the sched: packed for the SIMD
// kernels of core/packed_linear.h, or row-major for cblas on Accelerate.
struct gigaam_decode_weights {
    std::vector<float> embed;                          // (C, H) row-major
    core_packed_linear::PackedLinear lstm_ih, lstm_hh; // LSTM (4H, H); lstm_ih's bias = b_ih + b_hh
    core_packed_linear::PackedLinear enc, pred, out;   // joint.enc (Jh, d_model), .pred (Jh, H), .out (C, Jh)
    core_packed_linear::PackedLinear ctc;              // CTC head (C, d_model)
    int H = 0, Jh = 0, C = 0, D = 0;
    bool use_blas = false; // Accelerate cblas (row-major weights)
    bool initialised = false;
};

struct gigaam_model {
    gigaam_hparams hparams;

    ggml_tensor* mel_fb = nullptr;
    ggml_tensor* mel_window = nullptr;

    gigaam_pre_encode pre_encode;
    std::vector<gigaam_enc_layer> enc;
    gigaam_head head;

    // GigaAM-v4
    gigaam_zap_frontend zap_pre;
    std::vector<gigaam_zap_stack> zap;
    float zap_out_scale = 1.0f, zap_out_eps = 0.0f; // final RmsNorm scalars
    // The checkpoint's RoPE table (F16, (qdim/2, max_positions)). Optional:
    // without it, or past its end, RoPE is computed by ggml_rope_ext.
    ggml_tensor *zap_rope_cos = nullptr, *zap_rope_sin = nullptr;

    // Multilingual-v2 language conditioning. The embedding table (slots x
    // dim) is read to the host: a hint only ever needs one weighted sum of
    // its rows. Late fusion: enc + out(ReLU(in([enc, embedding]))).
    std::vector<float> lang_table;
    int lang_slots = 0, lang_dim = 0;
    ggml_tensor *lang_fusion_in_w = nullptr, *lang_fusion_in_b = nullptr;
    ggml_tensor *lang_fusion_out_w = nullptr, *lang_fusion_out_b = nullptr;

    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_backend_buffer_t buf_plain = nullptr; // what is not packed, if buf holds packed weights
    core_conformer::PwRepackBuf pw_q8;

    std::map<std::string, ggml_tensor*> tensors;
};

struct gigaam_vocab {
    std::vector<std::string> id_to_token;
};

struct gigaam_context {
    gigaam_context_params params;

    gigaam_model model;
    gigaam_vocab vocab;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;

    std::vector<uint8_t> compute_meta;
    gigaam_decode_weights dec;

    int n_threads = 4;
    int max_symbols = 10; // RNNTGreedyDecoding(max_symbols_per_step); the model's value after load

    // Multilingual-v2: the current language hint and its embedding (lang_dim
    // floats), fed to the encoder graph as "lang_emb".
    std::string lang_hint;
    std::vector<float> lang_emb;
};

// ===========================================================================
// Helpers
// ===========================================================================

static ggml_tensor* require(gigaam_model& m, const char* name) {
    return core_gguf::require(m.tensors, name, "gigaam");
}

static std::vector<float> tensor_to_f32(ggml_tensor* t) {
    if (!t)
        return {};
    const int64_t n = ggml_nelements(t);
    std::vector<float> out((size_t)n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, (size_t)n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t)n);
        ggml_backend_tensor_get(t, tmp.data(), 0, (size_t)n * sizeof(ggml_fp16_t));
        for (int64_t i = 0; i < n; i++)
            out[(size_t)i] = ggml_fp16_to_fp32(tmp[(size_t)i]);
    } else if (ggml_is_quantized(t->type)) {
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        const auto* traits = ggml_get_type_traits(t->type);
        if (traits && traits->to_float) {
            traits->to_float(raw.data(), out.data(), n);
        } else {
            fprintf(stderr, "gigaam: no dequant for type %d\n", (int)t->type);
            out.assign((size_t)n, 0.0f);
        }
    } else {
        fprintf(stderr, "gigaam: unsupported tensor type %d\n", (int)t->type);
        out.assign((size_t)n, 0.0f);
    }
    return out;
}

// Number of frames the conv1d subsampling produces, mirroring
// StridingSubsampling.calc_output_length: floor((L + 2p - k)/s) + 1 per stage.
static int gigaam_subsampled_len(const gigaam_hparams& hp, int T_mel) {
    const int k = (int)hp.subs_kernel;
    const int p = (k - 1) / 2;
    int len = T_mel;
    for (int i = 0; i < 2; i++) { // subsampling_factor 4 = two stride-2 stages
        len = (len + 2 * p - k) / 2 + 1;
        if (len < 0)
            len = 0;
    }
    return len;
}

// ===========================================================================
// Model loading
// ===========================================================================

// Integer array from the GGUF metadata (the v4 converter writes INT32).
static std::vector<int> gigaam_kv_int_array(gguf_context* gctx, const char* key) {
    std::vector<int> out;
    const int64_t k = gguf_find_key(gctx, key);
    if (k < 0 || gguf_get_kv_type(gctx, k) != GGUF_TYPE_ARRAY)
        return out;
    const size_t n = gguf_get_arr_n(gctx, k);
    const void* data = gguf_get_arr_data(gctx, k);
    if (gguf_get_arr_type(gctx, k) == GGUF_TYPE_INT32) {
        const auto* d = (const int32_t*)data;
        out.assign(d, d + n);
    } else if (gguf_get_arr_type(gctx, k) == GGUF_TYPE_UINT32) {
        const auto* d = (const uint32_t*)data;
        for (size_t i = 0; i < n; i++)
            out.push_back((int)d[i]);
    }
    return out;
}

// GigaAM-v4: per-stack geometry, one entry per stack in every array.
static bool gigaam_read_zap_geometry(gigaam_model& model, gguf_context* gctx) {
    auto& hp = model.hparams;
    const std::vector<int> ds = gigaam_kv_int_array(gctx, "gigaam.zap.downsampling");
    const std::vector<int> dim = gigaam_kv_int_array(gctx, "gigaam.zap.dim");
    const std::vector<int> layers = gigaam_kv_int_array(gctx, "gigaam.zap.n_layers");
    const std::vector<int> heads = gigaam_kv_int_array(gctx, "gigaam.zap.n_heads");
    const std::vector<int> qdim = gigaam_kv_int_array(gctx, "gigaam.zap.query_head_dim");
    const std::vector<int> vdim = gigaam_kv_int_array(gctx, "gigaam.zap.value_head_dim");
    const std::vector<int> ff = gigaam_kv_int_array(gctx, "gigaam.zap.ff_multiple");
    const std::vector<int> kernel = gigaam_kv_int_array(gctx, "gigaam.zap.conv_kernel");
    const std::vector<float> proj_scale = core_gguf::kv_f32_array(gctx, "gigaam.zap.proj_scale");
    hp.zap_frontend_channels = gigaam_kv_int_array(gctx, "gigaam.zap.frontend_channels");
    hp.zap_norm_eps = core_gguf::kv_f32(gctx, "gigaam.zap.norm_eps", hp.zap_norm_eps);

    const size_t n = ds.size();
    if (n == 0 || dim.size() != n || layers.size() != n || heads.size() != n || qdim.size() != n || vdim.size() != n ||
        ff.size() != n || kernel.size() != n || proj_scale.size() != n || hp.zap_frontend_channels.size() != 3) {
        fprintf(stderr, "gigaam: GigaAM-v4 GGUF has incomplete gigaam.zap.* geometry — re-convert with "
                        "models/convert-gigaam-v4-to-gguf.py\n");
        return false;
    }
    model.zap.resize(n);
    for (size_t s = 0; s < n; s++) {
        auto& st = model.zap[s];
        st.ds = ds[s];
        st.dim = dim[s];
        st.n_heads = heads[s];
        st.qdim = qdim[s];
        st.vdim = vdim[s];
        st.ff_mult = ff[s];
        st.conv_kernel = kernel[s];
        st.proj_scale = proj_scale[s];
        st.layers.resize((size_t)layers[s]);
    }
    hp.n_layers = (uint32_t)n;
    return true;
}

// Multilingual-v2 language conditioning: the embedding table (to the host),
// FiLM projections by global layer index, the late-fusion MLP. A GGUF
// without `gigaam.lang.codes` has none of them.
static bool gigaam_bind_language(gigaam_model& model) {
    const auto& hp = model.hparams;
    ggml_tensor* table = core_gguf::try_get(model.tensors, "lang.embedding.weight");
    if (hp.lang_codes.empty()) {
        if (table) {
            fprintf(stderr, "gigaam: lang.embedding.weight without gigaam.lang.codes\n");
            return false;
        }
        return true;
    }
    if (!table) {
        fprintf(stderr, "gigaam: gigaam.lang.codes without lang.embedding.weight\n");
        return false;
    }
    model.lang_dim = (int)table->ne[0];
    model.lang_slots = (int)table->ne[1];
    if (model.lang_slots < (int)hp.lang_codes.size() + 1) {
        fprintf(stderr, "gigaam: %d language slots for %zu languages\n", model.lang_slots, hp.lang_codes.size());
        return false;
    }
    model.lang_table = tensor_to_f32(table);

    bool ok = true;
    char buf[64];
    int global = 0, n_film = 0;
    for (auto& st : model.zap) {
        for (auto& L : st.layers) {
            snprintf(buf, sizeof(buf), "lang.film.%d.weight", global);
            L.film_w = core_gguf::try_get(model.tensors, buf);
            snprintf(buf, sizeof(buf), "lang.film.%d.bias", global);
            L.film_b = core_gguf::try_get(model.tensors, buf);
            if ((L.film_w != nullptr) != (L.film_b != nullptr) ||
                (L.film_w && (L.film_w->ne[0] != model.lang_dim || L.film_w->ne[1] != 2 * st.dim ||
                              L.film_b->ne[0] != 2 * st.dim))) {
                fprintf(stderr, "gigaam: FiLM projection of layer %d does not fit (dim %d)\n", global, st.dim);
                ok = false;
            }
            n_film += L.film_w != nullptr;
            global++;
        }
    }
    model.lang_fusion_in_w = core_gguf::try_get(model.tensors, "lang.fusion.in.weight");
    model.lang_fusion_in_b = core_gguf::try_get(model.tensors, "lang.fusion.in.bias");
    model.lang_fusion_out_w = core_gguf::try_get(model.tensors, "lang.fusion.out.weight");
    model.lang_fusion_out_b = core_gguf::try_get(model.tensors, "lang.fusion.out.bias");
    const bool fusion =
        model.lang_fusion_in_w || model.lang_fusion_in_b || model.lang_fusion_out_w || model.lang_fusion_out_b;
    if (fusion && !(model.lang_fusion_in_w && model.lang_fusion_in_b && model.lang_fusion_out_w &&
                    model.lang_fusion_out_b && model.lang_fusion_in_w->ne[0] == (int64_t)hp.d_model + model.lang_dim &&
                    model.lang_fusion_out_w->ne[1] == (int64_t)hp.d_model)) {
        fprintf(stderr, "gigaam: incomplete or mis-shaped late-fusion tensors\n");
        ok = false;
    }
    if (n_film == 0 && !fusion) {
        fprintf(stderr, "gigaam: language codes but neither FiLM nor late fusion\n");
        ok = false;
    }
    return ok;
}

// Tensors of the Zapformer encoder. The scalars (input_scale,
// residual_scales, the final RmsNorm's scale and eps) are read back to the
// host here: they only ever multiply whole tensors.
static bool gigaam_bind_zapformer(gigaam_model& model) {
    auto& f = model.zap_pre;
    f.conv1_w = require(model, "encoder.pre.conv1.weight");
    f.conv1_b = require(model, "encoder.pre.conv1.bias");
    f.conv2_w = require(model, "encoder.pre.conv2.weight");
    f.conv2_b = require(model, "encoder.pre.conv2.bias");
    f.conv3_w = require(model, "encoder.pre.conv3.weight");
    f.conv3_b = require(model, "encoder.pre.conv3.bias");
    f.dw_w = require(model, "encoder.pre.convnext.dw.weight");
    f.dw_b = require(model, "encoder.pre.convnext.dw.bias");
    f.pw1_w = require(model, "encoder.pre.convnext.pw1.weight");
    f.pw1_b = require(model, "encoder.pre.convnext.pw1.bias");
    f.pw2_w = require(model, "encoder.pre.convnext.pw2.weight");
    f.pw2_b = require(model, "encoder.pre.convnext.pw2.bias");
    f.out_w = require(model, "encoder.pre.out.weight");
    f.out_b = require(model, "encoder.pre.out.bias");
    bool ok = f.conv1_w && f.conv1_b && f.conv2_w && f.conv2_b && f.conv3_w && f.conv3_b && f.dw_w && f.dw_b &&
              f.pw1_w && f.pw1_b && f.pw2_w && f.pw2_b && f.out_w && f.out_b;

    char buf[160];
    for (size_t s = 0; s < model.zap.size(); s++) {
        auto& st = model.zap[s];
        auto get_stack = [&](const char* suf) {
            snprintf(buf, sizeof(buf), "encoder.stacks.%zu.%s", s, suf);
            return require(model, buf);
        };
        st.proj_w = get_stack("proj.weight");
        st.proj_t_w = get_stack("proj_t.weight");
        ggml_tensor* in_scale = get_stack("input_scale");
        ggml_tensor* res_scales = get_stack("residual_scales");
        ok = ok && st.proj_w && st.proj_t_w && in_scale && res_scales;
        if (in_scale)
            st.input_scale = tensor_to_f32(in_scale)[0];
        if (res_scales)
            st.residual_scales = tensor_to_f32(res_scales);
        if (st.residual_scales.size() != st.layers.size() + 1) {
            fprintf(stderr, "gigaam: stack %zu has %zu residual scales for %zu layers\n", s, st.residual_scales.size(),
                    st.layers.size());
            ok = false;
        }

        for (size_t i = 0; i < st.layers.size(); i++) {
            auto& L = st.layers[i];
            auto get = [&](const char* suf) {
                snprintf(buf, sizeof(buf), "encoder.stacks.%zu.layers.%zu.%s", s, i, suf);
                return require(model, buf);
            };
            L.ff1_in_w = get("ff1.in.weight");
            L.ff1_in_b = get("ff1.in.bias");
            L.ff1_out_w = get("ff1.out.weight");
            L.ff1_out_b = get("ff1.out.bias");
            L.attn_norm_w = get("attn.norm.weight");
            L.qk_w = get("attn.qk.weight");
            L.qk_b = get("attn.qk.bias");
            L.vg_w = get("attn.vg.weight");
            L.vg_b = get("attn.vg.bias");
            L.attn_out_w = get("attn.out.weight");
            L.attn_out_b = get("attn.out.bias");
            L.norm_w = get("norm.weight");
            ok = ok && L.ff1_in_w && L.ff1_in_b && L.ff1_out_w && L.ff1_out_b && L.attn_norm_w && L.qk_w && L.qk_b &&
                 L.vg_w && L.vg_b && L.attn_out_w && L.attn_out_b && L.norm_w;
            if (st.conv_kernel > 0) {
                L.conv_in_w = get("conv.in.weight");
                L.conv_in_b = get("conv.in.bias");
                L.conv_dw_w = get("conv.dw.weight");
                L.conv_dw_b = get("conv.dw.bias");
                L.conv_mean_w = get("conv.mean.weight");
                L.conv_out_w = get("conv.out.weight");
                L.conv_out_b = get("conv.out.bias");
                L.ff2_in_w = get("ff2.in.weight");
                L.ff2_in_b = get("ff2.in.bias");
                L.ff2_out_w = get("ff2.out.weight");
                L.ff2_out_b = get("ff2.out.bias");
                ok = ok && L.conv_in_w && L.conv_in_b && L.conv_dw_w && L.conv_dw_b && L.conv_mean_w && L.conv_out_w &&
                     L.conv_out_b && L.ff2_in_w && L.ff2_in_b && L.ff2_out_w && L.ff2_out_b;
            }
        }
    }

    model.zap_rope_cos = core_gguf::try_get(model.tensors, "encoder.rope.cos");
    model.zap_rope_sin = core_gguf::try_get(model.tensors, "encoder.rope.sin");
    if (model.zap_rope_cos && model.zap_rope_sin) {
        for (const auto& st : model.zap) {
            if (model.zap_rope_cos->ne[0] * 2 != st.qdim) {
                fprintf(stderr, "gigaam: RoPE table is %lld wide, stack qdim is %d\n",
                        (long long)model.zap_rope_cos->ne[0], st.qdim);
                ok = false;
            }
        }
    } else {
        model.zap_rope_cos = model.zap_rope_sin = nullptr;
    }

    if (!gigaam_bind_language(model))
        ok = false;

    ggml_tensor* out_scale = require(model, "encoder.out_norm.scale");
    ggml_tensor* out_eps = require(model, "encoder.out_norm.eps");
    if (out_scale && out_eps) {
        model.zap_out_scale = tensor_to_f32(out_scale)[0];
        model.zap_out_eps = tensor_to_f32(out_eps)[0];
    }
    return ok && out_scale && out_eps;
}

static bool gigaam_load_model(gigaam_model& model, gigaam_vocab& vocab, const char* path, ggml_backend_t backend) {
    {
        gguf_context* gctx = core_gguf::open_metadata(path);
        if (!gctx)
            return false;

        auto& hp = model.hparams;
        hp.sample_rate = core_gguf::kv_u32(gctx, "gigaam.sample_rate", hp.sample_rate);
        hp.n_mels = core_gguf::kv_u32(gctx, "gigaam.n_mels", hp.n_mels);
        hp.n_fft = core_gguf::kv_u32(gctx, "gigaam.n_fft", hp.n_fft);
        hp.win_length = core_gguf::kv_u32(gctx, "gigaam.win_length", hp.win_length);
        hp.hop_length = core_gguf::kv_u32(gctx, "gigaam.hop_length", hp.hop_length);
        hp.d_model = core_gguf::kv_u32(gctx, "gigaam.d_model", hp.d_model);
        hp.n_layers = core_gguf::kv_u32(gctx, "gigaam.n_layers", hp.n_layers);
        hp.n_heads = core_gguf::kv_u32(gctx, "gigaam.n_heads", hp.n_heads);
        hp.head_dim = core_gguf::kv_u32(gctx, "gigaam.head_dim", hp.head_dim);
        hp.ff_dim = core_gguf::kv_u32(gctx, "gigaam.ff_dim", hp.ff_dim);
        hp.subsampling_factor = core_gguf::kv_u32(gctx, "gigaam.subsampling_factor", hp.subsampling_factor);
        hp.subs_kernel = core_gguf::kv_u32(gctx, "gigaam.subs_kernel", hp.subs_kernel);
        hp.conv_kernel = core_gguf::kv_u32(gctx, "gigaam.conv_kernel", hp.conv_kernel);
        hp.rope_base = core_gguf::kv_f32(gctx, "gigaam.rope_base", hp.rope_base);
        hp.num_classes = core_gguf::kv_u32(gctx, "gigaam.num_classes", hp.num_classes);
        hp.blank_id = core_gguf::kv_u32(gctx, "gigaam.blank_id", hp.num_classes - 1);
        hp.vocab_size = core_gguf::kv_u32(gctx, "gigaam.vocab_size", hp.vocab_size);
        hp.frame_dur_cs = core_gguf::kv_u32(gctx, "gigaam.frame_dur_cs", hp.frame_dur_cs);
        hp.pred_hidden = core_gguf::kv_u32(gctx, "gigaam.pred_hidden", hp.pred_hidden);
        hp.joint_hidden = core_gguf::kv_u32(gctx, "gigaam.joint_hidden", hp.joint_hidden);
        hp.is_rnnt = core_gguf::kv_str(gctx, "gigaam.head_type", "rnnt") == "rnnt";
        hp.is_spm = core_gguf::kv_str(gctx, "gigaam.tokenizer_type", "spm") == "spm";
        hp.zapformer = core_gguf::kv_str(gctx, "gigaam.encoder_type", "conformer") == "zapformer";
        if (hp.zapformer && !gigaam_read_zap_geometry(model, gctx)) {
            core_gguf::free_metadata(gctx);
            return false;
        }
        hp.max_symbols = core_gguf::kv_u32(gctx, "gigaam.max_symbols", hp.max_symbols);
        if (hp.zapformer) {
            const std::string act = core_gguf::kv_str(gctx, "gigaam.zap.activation", "silu");
            if (act != "silu" && act != "swish") {
                fprintf(stderr, "gigaam: unknown gigaam.zap.activation '%s'\n", act.c_str());
                core_gguf::free_metadata(gctx);
                return false;
            }
            hp.zap_swish = act == "swish";
            hp.lang_codes = core_gguf::kv_str_array(gctx, "gigaam.lang.codes");
            hp.lang_default = core_gguf::kv_str(gctx, "gigaam.lang.default", "auto");
        }

        vocab.id_to_token = core_gguf::kv_str_array(gctx, "tokenizer.ggml.tokens");

        core_gguf::free_metadata(gctx);
    }

    core_gguf::WeightLoad wl;
    // Q8_0, 60 s of audio: 0.92 instead of 1.32 s with AMX, but slower in ggml's other packed layout.
    const bool pack = core_cpu_backend::is_cpu(backend) && core_gguf::amx_available();
    if (!(pack ? core_gguf::load_weights_repack(path, backend, {"encoder.layers."}, "gigaam", wl, /*prefer_amx=*/true)
               : core_gguf::load_weights(path, backend, "gigaam", wl)))
        return false;
    model.ctx = wl.ctx;
    model.buf = wl.buf;
    model.buf_plain = wl.buf_cpu;
    model.tensors = std::move(wl.tensors);

    model.mel_fb = require(model, "preprocessor.fb");
    model.mel_window = require(model, "preprocessor.window");

    if (model.hparams.zapformer) {
        if (!gigaam_bind_zapformer(model)) {
            fprintf(stderr, "gigaam: GigaAM-v4 GGUF is missing encoder tensors\n");
            return false;
        }
    } else {
        model.pre_encode.conv0_w = require(model, "encoder.pre.conv.0.weight");
        model.pre_encode.conv0_b = require(model, "encoder.pre.conv.0.bias");
        model.pre_encode.conv1_w = require(model, "encoder.pre.conv.2.weight");
        model.pre_encode.conv1_b = require(model, "encoder.pre.conv.2.bias");

        model.enc.resize(model.hparams.n_layers);
        for (uint32_t i = 0; i < model.hparams.n_layers; i++) {
            char buf[128];
            auto& e = model.enc[i];
            auto get = [&](const char* suf) {
                snprintf(buf, sizeof(buf), "encoder.layers.%u.%s", i, suf);
                return require(model, buf);
            };

            e.norm_ff1_w = get("norm_ff1.weight");
            e.norm_ff1_b = get("norm_ff1.bias");
            e.ff1_l1_w = get("ff1.linear1.weight");
            e.ff1_l1_b = get("ff1.linear1.bias");
            e.ff1_l2_w = get("ff1.linear2.weight");
            e.ff1_l2_b = get("ff1.linear2.bias");

            e.norm_attn_w = get("norm_attn.weight");
            e.norm_attn_b = get("norm_attn.bias");
            e.attn_q_w = get("attn.q.weight");
            e.attn_q_b = get("attn.q.bias");
            e.attn_k_w = get("attn.k.weight");
            e.attn_k_b = get("attn.k.bias");
            e.attn_v_w = get("attn.v.weight");
            e.attn_v_b = get("attn.v.bias");
            e.attn_out_w = get("attn.out.weight");
            e.attn_out_b = get("attn.out.bias");

            e.norm_conv_w = get("norm_conv.weight");
            e.norm_conv_b = get("norm_conv.bias");
            e.conv_pw1_w = get("conv.pw1.weight");
            e.conv_pw1_b = get("conv.pw1.bias");
            e.conv_dw_w = get("conv.dw.weight");
            e.conv_dw_b = get("conv.dw.bias");
            e.conv_ln_w = get("conv.ln.weight");
            e.conv_ln_b = get("conv.ln.bias");
            e.conv_pw2_w = get("conv.pw2.weight");
            e.conv_pw2_b = get("conv.pw2.bias");

            e.norm_ff2_w = get("norm_ff2.weight");
            e.norm_ff2_b = get("norm_ff2.bias");
            e.ff2_l1_w = get("ff2.linear1.weight");
            e.ff2_l1_b = get("ff2.linear1.bias");
            e.ff2_l2_w = get("ff2.linear2.weight");
            e.ff2_l2_b = get("ff2.linear2.bias");

            e.norm_out_w = get("norm_out.weight");
            e.norm_out_b = get("norm_out.bias");
        }
    }

    auto& h = model.head;
    if (model.hparams.is_rnnt) {
        h.embed_w = require(model, "decoder.embed.weight");
        h.lstm_w_ih = require(model, "decoder.lstm.0.w_ih");
        h.lstm_w_hh = require(model, "decoder.lstm.0.w_hh");
        h.lstm_b_ih = require(model, "decoder.lstm.0.b_ih");
        h.lstm_b_hh = require(model, "decoder.lstm.0.b_hh");
        h.joint_enc_w = require(model, "joint.enc.weight");
        h.joint_enc_b = require(model, "joint.enc.bias");
        h.joint_pred_w = require(model, "joint.pred.weight");
        h.joint_pred_b = require(model, "joint.pred.bias");
        h.joint_out_w = require(model, "joint.out.weight");
        h.joint_out_b = require(model, "joint.out.bias");
    } else {
        h.ctc_w = require(model, "head.ctc.weight");
        h.ctc_b = require(model, "head.ctc.bias");
    }

    if (model.hparams.zapformer) {
        std::string geo;
        for (const auto& st : model.zap) {
            char b[64];
            snprintf(b, sizeof(b), "%s%zux%d/%dh", geo.empty() ? "" : " ", st.layers.size(), st.dim, st.n_heads);
            geo += b;
        }
        fprintf(stderr, "gigaam: zapformer d_model=%u stacks=[%s] head=%s tokenizer=%s classes=%u vocab=%zu\n",
                model.hparams.d_model, geo.c_str(), model.hparams.is_rnnt ? "rnnt" : "ctc",
                model.hparams.is_spm ? "spm" : "charwise", model.hparams.num_classes, vocab.id_to_token.size());
        if (!model.hparams.lang_codes.empty())
            fprintf(stderr, "gigaam: %zu languages, default hint '%s'\n", model.hparams.lang_codes.size(),
                    model.hparams.lang_default.c_str());
    } else {
        fprintf(stderr, "gigaam: d_model=%u layers=%u heads=%u ff=%u head=%s tokenizer=%s classes=%u vocab=%zu\n",
                model.hparams.d_model, model.hparams.n_layers, model.hparams.n_heads, model.hparams.ff_dim,
                model.hparams.is_rnnt ? "rnnt" : "ctc", model.hparams.is_spm ? "spm" : "charwise",
                model.hparams.num_classes, vocab.id_to_token.size());
    }
    return true;
}

// ===========================================================================
// Log-mel — torchaudio MelSpectrogram + log(clamp(x, 1e-9, 1e9))
// ===========================================================================

// n_fft is 320 = 2^6 * 5, so the radix-2 transform does not apply; the shared
// mixed-radix helper recurses down to a 5-point DFT.
static void gigaam_fft_r2c(const float* in, int N, float* out) {
    core_fft::fft_nonpow2_r2c(in, N, out);
}

static std::vector<float> gigaam_compute_mel_impl(gigaam_context* ctx, const float* samples, int n_samples,
                                                  int& T_out) {
    const auto& hp = ctx->model.hparams;
    const int n_fft = (int)hp.n_fft;
    const int win = (int)hp.win_length;
    const int n_freqs = n_fft / 2 + 1;
    const int n_mels = (int)hp.n_mels;

    std::vector<float> window((size_t)win);
    ggml_backend_tensor_get(ctx->model.mel_window, window.data(), 0, (size_t)win * sizeof(float));

    std::vector<float> mel_fb((size_t)n_mels * n_freqs);
    ggml_backend_tensor_get(ctx->model.mel_fb, mel_fb.data(), 0, mel_fb.size() * sizeof(float));

    core_mel::Params p;
    p.n_fft = n_fft;
    p.hop_length = (int)hp.hop_length;
    p.win_length = win;
    p.n_mels = n_mels;
    p.spec_kind = core_mel::SpecKind::Power; // torchaudio power=2.0
    p.log_base = core_mel::LogBase::Ln;      // torch.log
    p.log_guard = core_mel::LogGuard::MaxClip;
    p.log_eps = 1e-9f;                      // x.clamp_(1e-9, 1e9)
    p.norm = core_mel::Normalization::None; // no z-norm, no clip-and-scale
    p.layout = core_mel::Layout::MelsTime;  // (n_mels, T) — conv1d channels
    p.fb_layout = core_mel::FbLayout::MelsFreqs;
    p.center_pad = false; // MelSpectrogram(center=False)
    p.preemph = 0.0f;
    p.drop_last_frame = false;
    p.n_threads = ctx->n_threads;

    return core_mel::compute(samples, n_samples, window.data(), win, mel_fb.data(), n_freqs, gigaam_fft_r2c, p, T_out);
}

// ===========================================================================
// Encoder graph
// ===========================================================================

static const float kLayerNormEps = 1e-5f;

// StridingSubsampling(subsampling='conv1d'): Conv1d(k, s=2, p=(k-1)/2) + ReLU,
// twice. `mel` is (T_mel, n_mels) in ggml terms (ne[0]=T fast) — which is the
// row-major (n_mels, T_mel) buffer core_mel produces. Returns (d_model, T_enc).
static ggml_tensor* gigaam_build_pre_encode(ggml_context* ctx0, ggml_tensor* mel, const gigaam_pre_encode& w, int K,
                                            int* out_T_enc) {
    const int p = (K - 1) / 2;
    auto bias_row = [&](ggml_tensor* b) { return ggml_reshape_2d(ctx0, b, 1, b->ne[0]); };

    ggml_tensor* cur = ggml_conv_1d(ctx0, w.conv0_w, mel, 2, p, 1); // (T1, 768)
    cur = ggml_add(ctx0, cur, bias_row(w.conv0_b));
    cur = ggml_relu(ctx0, cur);

    cur = ggml_conv_1d(ctx0, w.conv1_w, cur, 2, p, 1); // (T2, 768)
    cur = ggml_add(ctx0, cur, bias_row(w.conv1_b));
    cur = ggml_relu(ctx0, cur);

    if (out_T_enc)
        *out_T_enc = (int)cur->ne[0];

    // (T, d) → (d, T) for the conformer body.
    return ggml_cont(ctx0, ggml_transpose(ctx0, cur));
}

// One rotary Conformer block. `cur` is (d, T); `pos` is an I32 (T,) position
// vector for the RoPE. Returns (d, T).
static ggml_tensor* gigaam_build_block(ggml_context* ctx0, ggml_tensor* cur, ggml_tensor* pos, int T,
                                       const core_conformer::BlockWeights& e, const core_conformer::BlockParams& bp,
                                       float rope_base, bool use_flash) {
    const int d = bp.d;
    const int nh = bp.n_heads;
    const int hd = bp.head_dim;
    const int K = bp.K;
    const float eps = bp.ln_eps;

    auto mm_bias = [&](ggml_tensor* w, ggml_tensor* x, ggml_tensor* b) {
        ggml_tensor* y = ggml_mul_mat(ctx0, w, x);
        return b ? ggml_add(ctx0, y, b) : y;
    };

    // ---- FFN1 (macaron half) ----
    ggml_tensor* inpL = cur;
    ggml_tensor* x = ggml_norm_affine(ctx0, cur, e.norm_ff1_w, e.norm_ff1_b, eps);
    x = mm_bias(e.ff1_l1_w, x, e.ff1_l1_b);
    x = ggml_silu(ctx0, x);
    x = mm_bias(e.ff1_l2_w, x, e.ff1_l2_b);
    cur = ggml_add(ctx0, inpL, ggml_scale(ctx0, x, 0.5f));

    // ---- Rotary self-attention ----
    ggml_tensor* inpAttn = cur;
    x = ggml_norm_affine(ctx0, cur, e.norm_attn_w, e.norm_attn_b, eps);

    // RoPE on the layer input viewed as heads, BEFORE the projections (see
    // the file header). (d, T) → (hd, nh, T) is exactly the (T, B, h, d_k)
    // memory order the blueprint rotates.
    ggml_tensor* xh = ggml_reshape_3d(ctx0, x, hd, nh, T);
    ggml_tensor* xr = ggml_rope_ext(ctx0, xh, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, /*n_ctx_orig=*/0, rope_base,
                                    /*freq_scale=*/1.0f, /*ext_factor=*/0.0f, /*attn_factor=*/1.0f,
                                    /*beta_fast=*/0.0f, /*beta_slow=*/0.0f);
    ggml_tensor* xrot = ggml_reshape_2d(ctx0, xr, d, T);

    ggml_tensor* Q = mm_bias(e.attn_q_w, xrot, e.attn_q_b);
    ggml_tensor* Kp = mm_bias(e.attn_k_w, xrot, e.attn_k_b);
    ggml_tensor* Vp = mm_bias(e.attn_v_w, x, e.attn_v_b); // NOT rotated

    ggml_tensor* Q3 = ggml_permute(ctx0, ggml_reshape_3d(ctx0, Q, hd, nh, T), 0, 2, 1, 3);  // (hd, T, nh)
    ggml_tensor* K3 = ggml_permute(ctx0, ggml_reshape_3d(ctx0, Kp, hd, nh, T), 0, 2, 1, 3); // (hd, T, nh)
    ggml_tensor* V3 = ggml_reshape_3d(ctx0, Vp, hd, nh, T);                                 // (hd, nh, T)

    const float scale = 1.0f / sqrtf((float)hd);
    ggml_tensor* attn_out;
    if (use_flash) {
        ggml_tensor* V_f = ggml_permute(ctx0, V3, 0, 2, 1, 3); // (hd, T, nh)
        attn_out = ggml_flash_attn_ext(ctx0, Q3, K3, V_f, nullptr, scale, 0.0f, 0.0f);
        attn_out = ggml_reshape_2d(ctx0, attn_out, d, T);
    } else {
        ggml_tensor* scores = ggml_mul_mat(ctx0, ggml_cont(ctx0, K3), ggml_cont(ctx0, Q3)); // (T, T, nh)
        scores = ggml_soft_max_ext(ctx0, scores, nullptr, scale, 0.0f);
        ggml_tensor* V_hd = ggml_cont(ctx0, ggml_permute(ctx0, V3, 0, 2, 1, 3));  // (hd, T, nh)
        ggml_tensor* V_t = ggml_cont(ctx0, ggml_permute(ctx0, V_hd, 1, 0, 2, 3)); // (T, hd, nh)
        attn_out = ggml_mul_mat(ctx0, V_t, scores);                               // (hd, T, nh)
        attn_out = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, attn_out, 0, 2, 1, 3)), d, T);
    }
    attn_out = mm_bias(e.attn_out_w, attn_out, e.attn_out_b);
    cur = ggml_add(ctx0, inpAttn, attn_out);

    // ---- Convolution module ----
    ggml_tensor* inpConv = cur;
    x = ggml_norm_affine(ctx0, cur, e.norm_conv_w, e.norm_conv_b, eps);

    ggml_tensor* pw1_w = ggml_reshape_2d(ctx0, e.conv_pw1_w, d, 2 * d);
    ggml_tensor* cnv = mm_bias(pw1_w, x, e.conv_pw1_b);
    cnv = ggml_siglu_swapped(ctx0, cnv); // F.glu(dim=1): first_half * sigmoid(second_half)

    // Depthwise conv, kernel K, symmetric padding (K-1)/2 — the blueprint's
    // nn.Conv1d(padding=(kernel_size-1)//2), not a causal left-pad.
    ggml_tensor* dw_any = e.conv_dw_w_f32 ? e.conv_dw_w_f32 : e.conv_dw_w;
    if (bp.cpu_attn && core_cpu_depthwise::supported(dw_any)) {
        cnv = core_cpu_depthwise::conv1d(ctx0, cnv, ggml_reshape_2d(ctx0, dw_any, K, d), (K - 1) / 2, (K - 1) / 2);
    } else {
        ggml_tensor* dw_w_f32 = e.conv_dw_w_f32 ? e.conv_dw_w_f32 : ggml_cast(ctx0, e.conv_dw_w, GGML_TYPE_F32);
        ggml_tensor* dw_w_4d = ggml_reshape_4d(ctx0, dw_w_f32, K, 1, 1, d);
        cnv = ggml_cont(ctx0, ggml_transpose(ctx0, cnv)); // (d, T) → (T, d)
        cnv = ggml_reshape_4d(ctx0, cnv, T, 1, d, 1);
        cnv = ggml_conv_2d_dw_direct(ctx0, dw_w_4d, cnv, 1, 1, (K - 1) / 2, 0, 1, 1);
        cnv = ggml_cont(ctx0, ggml_permute(ctx0, cnv, 1, 2, 0, 3));
        cnv = ggml_reshape_2d(ctx0, cnv, d, T);
    }
    cnv = ggml_add(ctx0, cnv, ggml_reshape_2d(ctx0, e.conv_dw_b, d, 1));

    cnv = ggml_norm_affine(ctx0, cnv, e.conv_ln_w, e.conv_ln_b, eps); // conv_norm_type=layer_norm
    cnv = ggml_silu(ctx0, cnv);

    ggml_tensor* pw2_w = ggml_reshape_2d(ctx0, e.conv_pw2_w, d, d);
    cnv = mm_bias(pw2_w, cnv, e.conv_pw2_b);
    cur = ggml_add(ctx0, inpConv, cnv);

    // ---- FFN2 (macaron half) ----
    ggml_tensor* inpFF2 = cur;
    x = ggml_norm_affine(ctx0, cur, e.norm_ff2_w, e.norm_ff2_b, eps);
    x = mm_bias(e.ff2_l1_w, x, e.ff2_l1_b);
    x = ggml_silu(ctx0, x);
    x = mm_bias(e.ff2_l2_w, x, e.ff2_l2_b);
    cur = ggml_add(ctx0, inpFF2, ggml_scale(ctx0, x, 0.5f));

    // ---- Block final LN ----
    return ggml_norm_affine(ctx0, cur, e.norm_out_w, e.norm_out_b, eps);
}

// `dump` non-null → a named F32 snapshot per stage is added to the graph
// ("pre_enc", "layer_0" .. "layer_N-1") for the diff harness.
// `out_ctx0` receives the graph's ggml_context; the caller frees it once the
// outputs have been read back (the nodes themselves live in ctx->compute_meta,
// which the context does not own).
static ggml_cgraph* gigaam_build_graph_encoder(gigaam_context* ctx, int T_mel, bool dump, ggml_context** out_ctx0) {
    const auto& m = ctx->model;
    const auto& hp = m.hparams;

    ggml_init_params ip = {ctx->compute_meta.size(), ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 8192, false);

    // (T_mel, n_mels): ne[0]=T is the fast axis, matching core_mel's
    // MelsTime row-major (n_mels, T_mel) buffer and conv1d's (T, C_in).
    ggml_tensor* mel = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, T_mel, (int)hp.n_mels);
    ggml_set_name(mel, "mel");
    ggml_set_input(mel);

    int T = 0;
    ggml_tensor* cur = gigaam_build_pre_encode(ctx0, mel, m.pre_encode, (int)hp.subs_kernel, &T);
    if (dump) {
        ggml_tensor* snap = ggml_dup(ctx0, cur);
        ggml_set_name(snap, "pre_enc");
        ggml_set_output(snap);
        ggml_build_forward_expand(gf, snap);
    }

    ggml_tensor* pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    ggml_set_name(pos, "pos");
    ggml_set_input(pos);

    core_conformer::BlockParams bp = {};
    bp.cpu_attn = core_conformer::fc_cpu_ops(ctx->backend); // here only the depthwise convolution
    bp.d = (int)hp.d_model;
    bp.n_heads = (int)hp.n_heads;
    bp.head_dim = (int)hp.head_dim;
    bp.K = (int)hp.conv_kernel;
    bp.ln_eps = kLayerNormEps;

    const bool use_flash = ctx->params.use_flash || gigaam_flash_gate();
    for (uint32_t il = 0; il < hp.n_layers; il++) {
        cur = gigaam_build_block(ctx0, cur, pos, T, m.enc[il], bp, hp.rope_base, use_flash);
        if (dump) {
            char nm[32];
            snprintf(nm, sizeof(nm), "layer_%u", il);
            ggml_tensor* snap = ggml_dup(ctx0, cur);
            ggml_set_name(snap, nm);
            ggml_set_output(snap);
            ggml_build_forward_expand(gf, snap);
        }
    }

    ggml_set_name(cur, "enc_out");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);
    if (out_ctx0)
        *out_ctx0 = ctx0;
    return gf;
}

// ===========================================================================
// GigaAM-v4: Zapformer encoder
// ===========================================================================
//
// ZapformerEncoder.forward with chunk_size=-1 (offline, full context), from
// `modeling_gigaam.py` of ai-sage/GigaAM-v4. With batch 1 and full context
// the attention mask is all ones, so the only masking left is the padding
// frame added when the frame count is odd (see "padding" below).
//
// frontend   the log-mel is an image: time is the height, mel the width.
//            ggml layout [W=mel, H=time, C]. Causal padding is (mel ±1,
//            time 2 on the left); conv2/conv3 stride 2 with time padding 1,
//            so each halves the frame count as (L + 1) / 2. Every frame is
//            valid at batch 1, so the per-conv length masks are no-ops.
//            The flatten before `out` is channel-major: feature c*bins + f.
//
// stacks     a stack with downsampling ds concatenates ds neighbouring
//            frames along the features (frames 2j and 2j+1 → one 1536-wide
//            vector for the middle stack). That is a plain reshape of the
//            (d_model, T) tensor. Each stack:
//              x = proj(in) * s; bypass = r0 * x; x = input_scale * x
//              per layer: x = layer(x); bypass += r[i+1] * x
//              out = in + proj^T(bypass) * s
//
// layer      differs from the v3 Conformer in every block:
//              x = x0 + FF1(x0)                  no norm before it, no ½
//              q, k = qk(RMSNorm(x0))            queries/keys from the LAYER INPUT
//              v, g_in, g_out = vg(x)            values/gates from the FF1 output
//              RoPE on q and k AFTER the projection, interleaved pairs
//              (x[2i], x[2i+1]) = GGML_ROPE_TYPE_NORMAL, base 10000,
//              from the checkpoint's F16 table when the GGUF has it
//              x += out(attn(q, k, v * σ(g_in)) * σ(g_out))
//            outer stacks only (conv kernel > 0):
//              u, gate = in(x); u *= valid
//              x += out(SiLU((dwconv(u) + mean_t(u) * w_mean) * σ(gate)))
//              x += FF2(x)
//            out = RMSNorm(x0 + 0.25 * (x - x0))
//            `mean_t` is the mean over the valid frames: in full context
//            every query sees every key, so it is one vector for the chunk.
//
// padding    the frame count is padded to a multiple of max(ds) with zero
//            frames. Those frames are excluded as attention keys and from
//            the conv mean, zeroed before a downsampling stack, and dropped
//            at the end. They are inputs only when padding exists — an
//            input the graph never reads would stay unallocated.
//
// The last stack's output is left padded: the caller reads the first T
// frames, which are contiguous, instead of cutting them in the graph.
//
// GigaAM-Multilingual-v2 is the same encoder, larger, with three additions
// (all from `modeling_gigaam.py` of ai-sage/GigaAM-Multilingual-v2):
//
// activation  the constructor default "swish" instead of SiLU: SwishL in
//            the ConvNeXt block, SwishR everywhere else (zap_activate).
// FiLM        after layers 3, 7, 11, ... (global index across the stacks)
//            x = x * (1 + gamma) + beta, [gamma, beta] = W * emb + b. The
//            stack adds the FiLM'd output to its bypass.
// late fusion after the final RmsNorm: enc + out(ReLU(in([enc ; emb]))),
//            the embedding repeated over the frames.
// `emb` is one vector per utterance (the hint's weighted mix of the language
// embedding rows, computed on the host), the graph input "lang_emb".

static ggml_tensor* zap_linear(ggml_context* ctx0, ggml_tensor* w, ggml_tensor* x, ggml_tensor* b) {
    ggml_tensor* y = ggml_mul_mat(ctx0, w, x);
    return b ? ggml_add(ctx0, y, b) : y;
}

// Feature rows [start, start + count) of a (features, T) tensor, contiguous.
static ggml_tensor* zap_rows(ggml_context* ctx0, ggml_tensor* x, int64_t start, int64_t count) {
    return ggml_cont(ctx0, ggml_view_2d(ctx0, x, count, x->ne[1], x->nb[1], (size_t)start * x->nb[0]));
}

// _zap_activation: SiLU, or (Multilingual-v2) the shifted Swish pair
// SwishL / SwishR = silu(a * x + b) + c * x + d. `left` picks SwishL, which
// only the frontend's ConvNeXt block uses.
static ggml_tensor* zap_activate(ggml_context* ctx0, ggml_tensor* x, bool swish, bool left = false) {
    if (!swish)
        return ggml_silu(ctx0, x);
    const float a = left ? 0.639521598815918f : 0.683202862739563f;
    const float b = left ? -2.087040662765503f : -0.31602001190185547f;
    const float c = left ? -0.021007252857089043f : -0.012898006476461887f;
    const float d = left ? 0.2303316444158554f : 0.133248575988922f;
    return ggml_add(ctx0, ggml_silu(ctx0, ggml_scale_bias(ctx0, x, a, b)), ggml_scale_bias(ctx0, x, c, d));
}

static ggml_tensor* zap_ff(ggml_context* ctx0, ggml_tensor* x, ggml_tensor* in_w, ggml_tensor* in_b, ggml_tensor* out_w,
                           ggml_tensor* out_b, bool swish) {
    return zap_linear(ctx0, out_w, zap_activate(ctx0, zap_linear(ctx0, in_w, x, in_b), swish), out_b);
}

// LanguageFiLM: x * (1 + gamma) + beta, [gamma; beta] = W * emb + b.
// x is (dim, n), emb (emb_dim, 1).
static ggml_tensor* zap_film(ggml_context* ctx0, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, ggml_tensor* emb) {
    const int64_t dim = x->ne[0];
    ggml_tensor* gb = ggml_add(ctx0, ggml_mul_mat(ctx0, w, emb), b); // (2 * dim, 1)
    ggml_tensor* gamma = ggml_view_2d(ctx0, gb, dim, 1, gb->nb[1], 0);
    ggml_tensor* beta = ggml_view_2d(ctx0, gb, dim, 1, gb->nb[1], (size_t)dim * ggml_element_size(gb));
    return ggml_add(ctx0, ggml_mul(ctx0, x, ggml_scale_bias(ctx0, gamma, 1.0f, 1.0f)), beta);
}

// bias (C,) broadcast over a [W, H, C, 1] conv output
static ggml_tensor* zap_conv_bias(ggml_context* ctx0, ggml_tensor* x, ggml_tensor* b) {
    return ggml_add(ctx0, x, ggml_reshape_4d(ctx0, b, 1, 1, b->ne[0], 1));
}

// ZapformerFrontend + out projection. `mel` is (T_mel, n_mels) — ne[0]=T.
// Returns (d_model, T).
static ggml_tensor* zap_build_frontend(ggml_context* ctx0, ggml_tensor* mel, const gigaam_zap_frontend& f, int n_mels,
                                       bool swish) {
    const int64_t T_mel = mel->ne[0];
    ggml_tensor* x = ggml_cont(ctx0, ggml_transpose(ctx0, mel)); // (n_mels, T): mel is the width
    x = ggml_reshape_4d(ctx0, x, n_mels, T_mel, 1, 1);
    x = ggml_pad_ext(ctx0, x, 1, 1, 2, 0, 0, 0, 0, 0); // mel ±1, two causal frames on the left
    x = zap_activate(ctx0, zap_conv_bias(ctx0, ggml_conv_2d(ctx0, f.conv1_w, x, 1, 1, 0, 0, 1, 1), f.conv1_b), swish);
    x = zap_activate(ctx0, zap_conv_bias(ctx0, ggml_conv_2d(ctx0, f.conv2_w, x, 2, 2, 0, 1, 1, 1), f.conv2_b), swish);
    x = zap_activate(ctx0, zap_conv_bias(ctx0, ggml_conv_2d(ctx0, f.conv3_w, x, 2, 2, 0, 1, 1, 1), f.conv3_b), swish);
    const int64_t bins = x->ne[0], T = x->ne[1], C = x->ne[2]; // [bins, T, C]

    // ConvNeXt: causal depthwise 3x3, then two 1x1 convolutions as matmuls
    // over the channels.
    ggml_tensor* y = ggml_pad_ext(ctx0, x, 1, 1, 2, 0, 0, 0, 0, 0);
    y = zap_conv_bias(ctx0, ggml_conv_2d_dw_direct(ctx0, f.dw_w, y, 1, 1, 0, 0, 1, 1), f.dw_b);
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 1, 2, 0, 3)); // [bins, T, C] -> [C, bins, T]
    y = ggml_reshape_2d(ctx0, y, C, bins * T);
    y = zap_activate(ctx0, zap_linear(ctx0, f.pw1_w, y, f.pw1_b), swish, /*left=*/true);
    y = zap_linear(ctx0, f.pw2_w, y, f.pw2_b);
    y = ggml_reshape_3d(ctx0, y, C, bins, T);
    x = ggml_add(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 2, 0, 3)), y); // [C, bins, T]

    // x.transpose(1, 2).flatten(2): feature index c * bins + f
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3)); // [bins, C, T]
    x = ggml_reshape_2d(ctx0, x, bins * C, T);
    return zap_linear(ctx0, f.out_w, x, f.out_b);
}

// RoPE with the checkpoint's own cos/sin table, which modeling_gigaam.py
// stores (and applies) rounded to F16: apply_rope() rotates the interleaved
// pairs (x[2i], x[2i+1]) by cos/sin[pos, i]. Matching the rounding keeps the
// encoder at ~1e-5 of the reference instead of ~1e-4 with exact RoPE.
// x is (qd, H, n); cos and sin are (qd/2, n), already gathered by position.
static ggml_tensor* zap_rope_table(ggml_context* ctx0, ggml_tensor* x, ggml_tensor* cos, ggml_tensor* sin) {
    const int64_t half = x->ne[0] / 2, H = x->ne[1], n = x->ne[2];
    ggml_tensor* xp = ggml_reshape_4d(ctx0, x, 2, half, H, n);
    ggml_tensor* x0 = ggml_cont(ctx0, ggml_view_4d(ctx0, xp, 1, half, H, n, xp->nb[1], xp->nb[2], xp->nb[3], 0));
    ggml_tensor* x1 =
        ggml_cont(ctx0, ggml_view_4d(ctx0, xp, 1, half, H, n, xp->nb[1], xp->nb[2], xp->nb[3], xp->nb[0]));
    x0 = ggml_reshape_3d(ctx0, x0, half, H, n);
    x1 = ggml_reshape_3d(ctx0, x1, half, H, n);
    ggml_tensor* c = ggml_reshape_3d(ctx0, cos, half, 1, n);
    ggml_tensor* s = ggml_reshape_3d(ctx0, sin, half, 1, n);
    ggml_tensor* y0 = ggml_sub(ctx0, ggml_mul(ctx0, x0, c), ggml_mul(ctx0, x1, s));
    ggml_tensor* y1 = ggml_add(ctx0, ggml_mul(ctx0, x0, s), ggml_mul(ctx0, x1, c));
    ggml_tensor* y =
        ggml_concat(ctx0, ggml_reshape_4d(ctx0, y0, 1, half, H, n), ggml_reshape_4d(ctx0, y1, 1, half, H, n), 0);
    return ggml_reshape_3d(ctx0, y, 2 * half, H, n);
}

// Positional rotation for one stack: the table rows for its positions, or
// nothing when ggml_rope_ext is used instead.
struct zap_rope {
    ggml_tensor* pos = nullptr; // I32 (n,)
    ggml_tensor* cos = nullptr; // (qd/2, n) or nullptr
    ggml_tensor* sin = nullptr;
    float base = 10000.0f;
};

static ggml_tensor* zap_apply_rope(ggml_context* ctx0, ggml_tensor* x, const zap_rope& r) {
    if (r.cos)
        return zap_rope_table(ctx0, x, r.cos, r.sin);
    return ggml_rope_ext(ctx0, x, r.pos, nullptr, (int)x->ne[0], GGML_ROPE_TYPE_NORMAL, 0, r.base, 1.0f, 0.0f, 1.0f,
                         0.0f, 0.0f);
}

// One ZapformerLayer. x0 is (d, n). `n_keys` frames from the start are valid
// keys; `valid` (1, n) zeroes the padded frames in the conv module (nullptr
// when there are none).
static ggml_tensor* zap_build_layer(ggml_context* ctx0, ggml_tensor* x0, const gigaam_zap_layer& L,
                                    const gigaam_zap_stack& st, const zap_rope& rope, ggml_tensor* valid, int n_keys,
                                    float eps, bool use_flash, bool swish) {
    const int64_t n = x0->ne[1];
    const int H = st.n_heads, qd = st.qdim, vd = st.vdim;

    ggml_tensor* x = ggml_add(ctx0, x0, zap_ff(ctx0, x0, L.ff1_in_w, L.ff1_in_b, L.ff1_out_w, L.ff1_out_b, swish));

    // ---- gated attention ----
    ggml_tensor* qk = zap_linear(ctx0, L.qk_w, ggml_mul(ctx0, ggml_rms_norm(ctx0, x0, eps), L.attn_norm_w), L.qk_b);
    ggml_tensor* q = ggml_reshape_3d(ctx0, zap_rows(ctx0, qk, 0, (int64_t)H * qd), qd, H, n);
    ggml_tensor* k = ggml_reshape_3d(ctx0, zap_rows(ctx0, qk, (int64_t)H * qd, (int64_t)H * qd), qd, H, n);
    q = zap_apply_rope(ctx0, q, rope);
    k = zap_apply_rope(ctx0, k, rope);

    ggml_tensor* vg = zap_linear(ctx0, L.vg_w, x, L.vg_b);
    const int64_t hv = (int64_t)H * vd;
    ggml_tensor* v = ggml_mul(ctx0, zap_rows(ctx0, vg, 0, hv), ggml_sigmoid(ctx0, zap_rows(ctx0, vg, hv, hv)));
    ggml_tensor* gate_out = ggml_sigmoid(ctx0, zap_rows(ctx0, vg, 2 * hv, hv));
    v = ggml_reshape_3d(ctx0, v, vd, H, n);

    if (n_keys < n) { // padded frames are not keys
        k = ggml_view_3d(ctx0, k, qd, H, n_keys, k->nb[1], k->nb[2], 0);
        v = ggml_view_3d(ctx0, v, vd, H, n_keys, v->nb[1], v->nb[2], 0);
    }

    ggml_tensor* Q3 = ggml_permute(ctx0, q, 0, 2, 1, 3); // (qd, n, H)
    ggml_tensor* K3 = ggml_permute(ctx0, k, 0, 2, 1, 3); // (qd, n_keys, H)
    const float scale = 1.0f / sqrtf((float)qd);
    ggml_tensor* attn;
    if (use_flash) {
        ggml_tensor* V3 = ggml_permute(ctx0, v, 0, 2, 1, 3); // (vd, n_keys, H)
        attn = ggml_flash_attn_ext(ctx0, Q3, K3, V3, nullptr, scale, 0.0f, 0.0f);
        attn = ggml_reshape_2d(ctx0, attn, hv, n);
    } else {
        ggml_tensor* scores = ggml_mul_mat(ctx0, ggml_cont(ctx0, K3), ggml_cont(ctx0, Q3)); // (n_keys, n, H)
        scores = ggml_soft_max_ext(ctx0, scores, nullptr, scale, 0.0f);
        ggml_tensor* V_t = ggml_cont(ctx0, ggml_permute(ctx0, v, 1, 2, 0, 3)); // (n_keys, vd, H)
        attn = ggml_mul_mat(ctx0, V_t, scores);                                // (vd, n, H)
        attn = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, attn, 0, 2, 1, 3)), hv, n);
    }
    x = ggml_add(ctx0, x, zap_linear(ctx0, L.attn_out_w, ggml_mul(ctx0, attn, gate_out), L.attn_out_b));

    if (st.conv_kernel > 0) {
        // ---- convolution module ----
        const int64_t d = x->ne[0];
        const int K = st.conv_kernel;
        ggml_tensor* ug = zap_linear(ctx0, L.conv_in_w, x, L.conv_in_b);
        ggml_tensor* u = zap_rows(ctx0, ug, 0, d);
        ggml_tensor* gate = ggml_sigmoid(ctx0, zap_rows(ctx0, ug, d, d));
        if (valid)
            u = ggml_mul(ctx0, u, valid);
        ggml_tensor* ut = ggml_cont(ctx0, ggml_transpose(ctx0, u)); // (n, d)

        ggml_tensor* mean = ggml_reshape_2d(ctx0, ggml_sum_rows(ctx0, ut), d, 1);
        mean = ggml_mul(ctx0, ggml_scale(ctx0, mean, 1.0f / (float)n_keys), L.conv_mean_w);

        // depthwise Conv1d(k=K, padding=(K-1)/2), as v3's conv module
        ggml_tensor* dw_w = ggml_reshape_4d(ctx0, L.conv_dw_w, K, 1, 1, d);
        ggml_tensor* y = ggml_reshape_4d(ctx0, ut, n, 1, d, 1);
        y = ggml_conv_2d_dw_direct(ctx0, dw_w, y, 1, 1, (K - 1) / 2, 0, 1, 1);
        y = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, y, 1, 2, 0, 3)), d, n);
        y = ggml_add(ctx0, ggml_add(ctx0, y, L.conv_dw_b), mean);
        y = zap_activate(ctx0, ggml_mul(ctx0, y, gate), swish);
        x = ggml_add(ctx0, x, zap_linear(ctx0, L.conv_out_w, y, L.conv_out_b));

        x = ggml_add(ctx0, x, zap_ff(ctx0, x, L.ff2_in_w, L.ff2_in_b, L.ff2_out_w, L.ff2_out_b, swish));
    }

    // norm(residual + 0.25 * (x - residual))
    x = ggml_add(ctx0, x0, ggml_scale(ctx0, ggml_sub(ctx0, x, x0), 0.25f));
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), L.norm_w);
}

// Encoder frames for T_mel mel frames: (L + 1) / 2 per stride-2 convolution.
static int gigaam_zap_frames(int T_mel) {
    return ((T_mel + 1) / 2 + 1) / 2;
}

static int gigaam_zap_max_ds(const gigaam_model& m) {
    int out = 1;
    for (const auto& st : m.zap)
        out = std::max(out, st.ds);
    return out;
}

// Graph inputs: "mel", "pos" (I32, padded length) and — only when there is
// padding — "zap_valid" (1, T_pad) plus "zap_valid_<s>" for the stacks whose
// kept frames include padding. Outputs: "enc_out" (d_model, T_pad), and with
// `dump` "pre_enc" (d_model, T) and "layer_<s>" (d_model, T_pad) per stack.
static ggml_cgraph* gigaam_build_graph_zapformer(gigaam_context* ctx, int T_mel, bool dump, ggml_context** out_ctx0) {
    const auto& m = ctx->model;
    const auto& hp = m.hparams;

    ggml_init_params ip = {ctx->compute_meta.size(), ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 8192, false);

    ggml_tensor* mel = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, T_mel, (int)hp.n_mels);
    ggml_set_name(mel, "mel");
    ggml_set_input(mel);

    ggml_tensor* x = zap_build_frontend(ctx0, mel, m.zap_pre, (int)hp.n_mels, hp.zap_swish);
    const int T = (int)x->ne[1];
    if (dump) {
        ggml_tensor* snap = ggml_dup(ctx0, x);
        ggml_set_name(snap, "pre_enc");
        ggml_set_output(snap);
        ggml_build_forward_expand(gf, snap);
    }

    const int max_ds = gigaam_zap_max_ds(m);
    const int T_pad = (T + max_ds - 1) / max_ds * max_ds;
    const int64_t embed = x->ne[0];
    ggml_tensor* valid = nullptr;
    if (T_pad > T) {
        x = ggml_pad(ctx0, x, 0, T_pad - T, 0, 0);
        valid = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, T_pad);
        ggml_set_name(valid, "zap_valid");
        ggml_set_input(valid);
    }

    ggml_tensor* pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T_pad);
    ggml_set_name(pos, "pos");
    ggml_set_input(pos);

    // Multilingual-v2: the language embedding, one vector per utterance.
    ggml_tensor* lang_emb = nullptr;
    if (m.lang_dim > 0) {
        lang_emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, m.lang_dim, 1);
        ggml_set_name(lang_emb, "lang_emb");
        ggml_set_input(lang_emb);
    }

    const bool use_flash = ctx->params.use_flash || gigaam_flash_gate();
    for (size_t s = 0; s < m.zap.size(); s++) {
        const auto& st = m.zap[s];
        const int n = T_pad / st.ds;
        const int n_keys = (T + st.ds - 1) / st.ds; // valid[::ds]
        if (st.ds > 1 && valid)
            x = ggml_mul(ctx0, x, valid);
        ggml_tensor* in = ggml_reshape_2d(ctx0, ggml_cont(ctx0, x), embed * st.ds, n);

        ggml_tensor* stack_valid = nullptr;
        if (n_keys < n) {
            if (st.ds == 1) {
                stack_valid = valid;
            } else {
                char nm[32];
                snprintf(nm, sizeof(nm), "zap_valid_%zu", s);
                stack_valid = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n);
                ggml_set_name(stack_valid, nm);
                ggml_set_input(stack_valid);
            }
        }
        zap_rope rope;
        rope.pos = ggml_view_1d(ctx0, pos, n, 0);
        rope.base = hp.rope_base;
        if (m.zap_rope_cos && n <= m.zap_rope_cos->ne[1]) {
            rope.cos = ggml_get_rows(ctx0, m.zap_rope_cos, rope.pos);
            rope.sin = ggml_get_rows(ctx0, m.zap_rope_sin, rope.pos);
        }

        ggml_tensor* h = ggml_scale(ctx0, ggml_mul_mat(ctx0, st.proj_w, in), st.proj_scale);
        ggml_tensor* bypass = ggml_scale(ctx0, h, st.residual_scales[0]);
        ggml_tensor* cur = ggml_scale(ctx0, h, st.input_scale);
        for (size_t i = 0; i < st.layers.size(); i++) {
            cur = zap_build_layer(ctx0, cur, st.layers[i], st, rope, stack_valid, n_keys, hp.zap_norm_eps, use_flash,
                                  hp.zap_swish);
            if (st.layers[i].film_w)
                cur = zap_film(ctx0, cur, st.layers[i].film_w, st.layers[i].film_b, lang_emb);
            bypass = ggml_add(ctx0, bypass, ggml_scale(ctx0, cur, st.residual_scales[i + 1]));
        }
        x = ggml_add(ctx0, in, ggml_scale(ctx0, ggml_mul_mat(ctx0, st.proj_t_w, bypass), st.proj_scale));
        x = ggml_reshape_2d(ctx0, x, embed, T_pad);

        if (dump) {
            char nm[32];
            snprintf(nm, sizeof(nm), "layer_%zu", s);
            ggml_tensor* snap = ggml_dup(ctx0, x);
            ggml_set_name(snap, nm);
            ggml_set_output(snap);
            ggml_build_forward_expand(gf, snap);
        }
    }

    // RmsNorm without weight: x * scale / sqrt(mean(x^2) + eps^2)
    x = ggml_scale(ctx0, ggml_rms_norm(ctx0, x, m.zap_out_eps * m.zap_out_eps), m.zap_out_scale);
    if (m.lang_fusion_in_w) {
        // LanguageLateFusion: enc + out(ReLU(in([enc ; emb]))), emb repeated over the frames
        ggml_tensor* rep = ggml_repeat_4d(ctx0, lang_emb, m.lang_dim, x->ne[1], 1, 1);
        ggml_tensor* h = zap_linear(ctx0, m.lang_fusion_in_w, ggml_concat(ctx0, x, rep, 0), m.lang_fusion_in_b);
        x = ggml_add(ctx0, x, zap_linear(ctx0, m.lang_fusion_out_w, ggml_relu(ctx0, h), m.lang_fusion_out_b));
    }
    ggml_set_name(x, "enc_out");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    if (out_ctx0)
        *out_ctx0 = ctx0;
    return gf;
}

static bool gigaam_ensure_sched(gigaam_context* ctx) {
    if (ctx->sched)
        return true;
    ggml_backend_t backends[2] = {ctx->backend, ctx->backend_cpu};
    const int n_be = (ctx->backend != ctx->backend_cpu) ? 2 : 1;
    ctx->sched = ggml_backend_sched_new(backends, nullptr, n_be, 8192, false, false);
    return ctx->sched != nullptr;
}

// Run the encoder. `dump_out`/`dump_count` optionally receive the per-stage
// snapshots (slot 0 = pre-encode, 1..n_layers = conformer blocks).
static bool gigaam_run_encoder_impl(gigaam_context* ctx, const float* mel, int n_mels, int T_mel,
                                    std::vector<float>& enc_out, int& T_enc, int& d_model_out, float** dump_out,
                                    int dump_count) {
    if (n_mels != (int)ctx->model.hparams.n_mels) {
        fprintf(stderr, "gigaam: mel has %d bands, model expects %u\n", n_mels, ctx->model.hparams.n_mels);
        return false;
    }
    const bool dump = dump_out != nullptr && dump_count > 0;

    const bool zap = ctx->model.hparams.zapformer;
    ggml_context* ctx0 = nullptr;
    ggml_cgraph* gf = zap ? gigaam_build_graph_zapformer(ctx, T_mel, dump, &ctx0)
                          : gigaam_build_graph_encoder(ctx, T_mel, dump, &ctx0);
    // Freeing ctx0 does NOT free the graph nodes (they live in
    // ctx->compute_meta), so every early return still has to release it.
    struct Ctx0Guard {
        ggml_context* c;
        ~Ctx0Guard() {
            if (c)
                ggml_free(c);
        }
    } ctx0_guard{ctx0};
    if (!gf)
        return false;
    if (!gigaam_ensure_sched(ctx))
        return false;

    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        fprintf(stderr, "gigaam: sched alloc encoder graph failed\n");
        return false;
    }

    ggml_tensor* mel_t = ggml_graph_get_tensor(gf, "mel");
    ggml_backend_tensor_set(mel_t, mel, 0, (size_t)n_mels * T_mel * sizeof(float));

    ggml_tensor* enc_t = ggml_graph_get_tensor(gf, "enc_out");
    // v4: enc_out keeps the padding frame, if any; the first T_enc frames are
    // the real ones and are read as a contiguous prefix below.
    T_enc = zap ? gigaam_zap_frames(T_mel) : (int)enc_t->ne[1];
    d_model_out = (int)enc_t->ne[0];

    ggml_tensor* pos_t = ggml_graph_get_tensor(gf, "pos");
    std::vector<int32_t> pos((size_t)pos_t->ne[0]);
    for (size_t i = 0; i < pos.size(); i++)
        pos[i] = (int32_t)i;
    ggml_backend_tensor_set(pos_t, pos.data(), 0, pos.size() * sizeof(int32_t));

    if (zap) {
        // Padding masks: "zap_valid" over the padded frames, "zap_valid_<s>"
        // over a downsampling stack's kept frames.
        auto set_valid = [&](const char* name, int ds) {
            ggml_tensor* t = ggml_graph_get_tensor(gf, name);
            if (!t || !t->buffer)
                return;
            std::vector<float> v((size_t)t->ne[1]);
            for (size_t j = 0; j < v.size(); j++)
                v[j] = (int)j * ds < T_enc ? 1.0f : 0.0f;
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
        };
        set_valid("zap_valid", 1);
        for (size_t s = 0; s < ctx->model.zap.size(); s++) {
            char nm[32];
            snprintf(nm, sizeof(nm), "zap_valid_%zu", s);
            set_valid(nm, ctx->model.zap[s].ds);
        }
        ggml_tensor* lang_t = ggml_graph_get_tensor(gf, "lang_emb");
        if (lang_t && lang_t->buffer)
            ggml_backend_tensor_set(lang_t, ctx->lang_emb.data(), 0, ctx->lang_emb.size() * sizeof(float));
    }

    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "gigaam: encoder graph compute failed\n");
        return false;
    }

    enc_out.resize((size_t)T_enc * d_model_out);
    ggml_backend_tensor_get(enc_t, enc_out.data(), 0, enc_out.size() * sizeof(float));

    if (dump) {
        const size_t nb = (size_t)T_enc * d_model_out * sizeof(float);
        if (dump_out[0]) {
            ggml_tensor* t = ggml_graph_get_tensor(gf, "pre_enc");
            if (t)
                ggml_backend_tensor_get(t, dump_out[0], 0, nb);
        }
        for (uint32_t il = 0; il + 1 < (uint32_t)dump_count && il < ctx->model.hparams.n_layers; il++) {
            if (!dump_out[il + 1])
                continue;
            char nm[32];
            snprintf(nm, sizeof(nm), "layer_%u", il);
            ggml_tensor* t = ggml_graph_get_tensor(gf, nm);
            if (t)
                ggml_backend_tensor_get(t, dump_out[il + 1], 0, nb);
        }
    }

    if (gigaam_debug_enabled()) {
        double mn = 1e30, mx = -1e30, sum = 0.0;
        for (float v : enc_out) {
            mn = std::min(mn, (double)v);
            mx = std::max(mx, (double)v);
            sum += v;
        }
        fprintf(stderr, "gigaam: enc_out T=%d d=%d min=%.4f max=%.4f mean=%.6f\n", T_enc, d_model_out, mn, mx,
                sum / (double)enc_out.size());
    }
    return true;
}

// ===========================================================================
// Decode-path CPU weights
// ===========================================================================

static void gigaam_init_decode_weights(gigaam_context* ctx) {
    auto& W = ctx->dec;
    if (W.initialised)
        return;
    const auto& hp = ctx->model.hparams;
    const auto& h = ctx->model.head;

    using core_packed_linear::Isa;
    const bool force_scalar = gigaam_force_scalar();
#if defined(HAVE_ACCELERATE)
    W.use_blas = !force_scalar;
#else
    W.use_blas = false;
#endif
    // cblas and the scalar A/B path read the plain row-major layout.
    const Isa isa = (W.use_blas || force_scalar) ? Isa::scalar : core_packed_linear::best_isa();

    W.D = (int)hp.d_model;
    W.C = (int)hp.num_classes;
    if (hp.is_rnnt) {
        W.H = (int)hp.pred_hidden;
        W.Jh = (int)hp.joint_hidden;
        W.C = (int)h.joint_out_b->ne[0];
        W.embed = tensor_to_f32(h.embed_w);
        const int H4 = 4 * W.H;
        {
            const auto w_ih = tensor_to_f32(h.lstm_w_ih), w_hh = tensor_to_f32(h.lstm_w_hh);
            const auto b_ih = tensor_to_f32(h.lstm_b_ih), b_hh = tensor_to_f32(h.lstm_b_hh);
            std::vector<float> bias((size_t)H4);
            for (int j = 0; j < H4; j++)
                bias[(size_t)j] = b_ih[(size_t)j] + b_hh[(size_t)j];
            W.lstm_ih.reset(w_ih.data(), bias.data(), H4, W.H, isa);
            W.lstm_hh.reset(w_hh.data(), nullptr, H4, W.H, isa);
        }
        {
            const auto w = tensor_to_f32(h.joint_enc_w), b = tensor_to_f32(h.joint_enc_b);
            W.enc.reset(w.data(), b.data(), W.Jh, W.D, isa);
        }
        {
            const auto w = tensor_to_f32(h.joint_pred_w), b = tensor_to_f32(h.joint_pred_b);
            W.pred.reset(w.data(), b.data(), W.Jh, W.H, isa);
        }
        {
            const auto w = tensor_to_f32(h.joint_out_w), b = tensor_to_f32(h.joint_out_b);
            W.out.reset(w.data(), b.data(), W.C, W.Jh, isa);
        }
    } else {
        W.C = (int)h.ctc_b->ne[0];
        const auto w = tensor_to_f32(h.ctc_w), b = tensor_to_f32(h.ctc_b);
        W.ctc.reset(w.data(), b.data(), W.C, W.D, isa);
    }
    if (gigaam_debug_enabled())
        fprintf(stderr, "gigaam: decoder kernels: %s\n", W.use_blas ? "cblas" : core_packed_linear::isa_name(isa));
    W.initialised = true;
}

// Per-step work (one joint window, one LSTM step) is split across threads
// only when there is an OpenMP team to reuse: without one, launching
// std::threads for every step costs more than the step.
static int gigaam_step_threads(const gigaam_context* ctx) {
#if defined(_OPENMP)
    return ctx->n_threads;
#else
    (void)ctx;
    return 1;
#endif
}

// y[c] = b + L·x[c] for n_cols columns (x rows ldx apart, y rows ldy apart).
static void gigaam_linear(const gigaam_decode_weights& W, const core_packed_linear::PackedLinear& L, const float* x,
                          size_t ldx, int n_cols, float* y, size_t ldy, int n_threads) {
#if defined(HAVE_ACCELERATE)
    if (W.use_blas) {
        for (int c = 0; c < n_cols; c++) {
            float* yc = y + (size_t)c * ldy;
            std::memcpy(yc, L.b.data(), (size_t)L.n_out * sizeof(float));
            cblas_sgemv(CblasRowMajor, CblasNoTrans, L.n_out, L.n_in, 1.0f, L.rows(), L.n_in, x + (size_t)c * ldx, 1,
                        1.0f, yc, 1);
        }
        return;
    }
#else
    (void)W;
#endif
    core_packed_linear::run(L, x, ldx, n_cols, y, ldy, n_threads);
}

// ===========================================================================
// RNN-T predictor / joint (CPU)
// ===========================================================================

struct gigaam_lstm_state {
    std::vector<float> h, c, gates;
    void init(int H) {
        h.assign((size_t)H, 0.0f);
        c.assign((size_t)H, 0.0f);
        gates.assign((size_t)4 * H, 0.0f);
    }
};

// One PyTorch LSTM cell step, gate order [i, f, g, o]. The gate
// pre-activations are b_ih + b_hh + sum_k (w_ih·x + w_hh·h), one paired
// multiply-add per k, in k order (core_packed_linear::run_dual).
static void gigaam_lstm_step(const gigaam_decode_weights& W, const float* x_in, gigaam_lstm_state& st,
                             std::vector<float>& h_out, int n_threads) {
    const int H = W.H;
    float* gates = st.gates.data();
#if defined(HAVE_ACCELERATE)
    if (W.use_blas) {
        const int H4 = 4 * H;
        std::memcpy(gates, W.lstm_ih.b.data(), (size_t)H4 * sizeof(float));
        cblas_sgemv(CblasRowMajor, CblasNoTrans, H4, H, 1.0f, W.lstm_ih.rows(), H, x_in, 1, 1.0f, gates, 1);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, H4, H, 1.0f, W.lstm_hh.rows(), H, st.h.data(), 1, 1.0f, gates, 1);
    } else
#endif
    {
        core_packed_linear::run_dual(W.lstm_ih, W.lstm_hh, x_in, st.h.data(), gates, n_threads);
    }
    auto sig = [](float v) { return 1.0f / (1.0f + expf(-v)); };
    h_out.resize((size_t)H);
    for (int j = 0; j < H; j++) {
        const float i_g = sig(gates[(size_t)(0 * H + j)]);
        const float f_g = sig(gates[(size_t)(1 * H + j)]);
        const float g_g = tanhf(gates[(size_t)(2 * H + j)]);
        const float o_g = sig(gates[(size_t)(3 * H + j)]);
        st.c[(size_t)j] = f_g * st.c[(size_t)j] + i_g * g_g;
        h_out[(size_t)j] = o_g * tanhf(st.c[(size_t)j]);
    }
    st.h = h_out;
}

// RNNTDecoder.predict(x, state): x == nullptr feeds the all-zeros embedding
// (the blueprint's `torch.zeros((batch, 1, pred_hidden))` branch), otherwise
// the embedding row for `token_id`.
static void gigaam_predictor_step(const gigaam_decode_weights& W, const int* token_id, gigaam_lstm_state& st,
                                  std::vector<float>& pred_out, int n_threads) {
    std::vector<float> x((size_t)W.H, 0.0f);
    if (token_id)
        std::memcpy(x.data(), W.embed.data() + (size_t)(*token_id) * W.H, (size_t)W.H * sizeof(float));
    gigaam_lstm_step(W, x.data(), st, pred_out, n_threads);
}

// ReLU(enc(f) + pred(g)) — the joint_net input; proj_enc and pred_proj
// already carry their biases.
static void gigaam_joint_hidden(int Jh, const float* proj_enc, const float* pred_proj, float* mid) {
    for (int i = 0; i < Jh; i++) {
        const float v = proj_enc[i] + pred_proj[i];
        mid[i] = v > 0.0f ? v : 0.0f;
    }
}

struct gigaam_argmax_part {
    float v;
    int i;
};

// joint_net's output layer for n_cols hidden vectors — RAW logits. The
// blueprint's log_softmax is argmax-invariant, so greedy decode skips it;
// the diff harness compares the same raw values (see gigaam.py's
// joint_logits_t0). `tok[c]` gets the first index of column c's maximum,
// exactly what the sequential `if (logits[v] > best)` scan returns: each
// worker scans its own rows and the partial winners are merged in row order
// with the same strict comparison.
static void gigaam_joint_out(const gigaam_decode_weights& W, const float* mid, int n_cols, float* logits, int* tok,
                             int n_threads, std::vector<gigaam_argmax_part>& part) {
    const auto& L = W.out;
    const int C = W.C;
    if (W.use_blas) {
        gigaam_linear(W, L, mid, (size_t)W.Jh, n_cols, logits, (size_t)C, 1);
        for (int c = 0; c < n_cols; c++) {
            const float* lg = logits + (size_t)c * C;
            int best_i = 0;
            float best = lg[0];
            for (int v = 1; v < C; v++) {
                if (lg[v] > best) {
                    best = lg[v];
                    best_i = v;
                }
            }
            tok[c] = best_i;
        }
        return;
    }
    const int nb = L.n_blocks;
    part.assign((size_t)n_cols * nb, gigaam_argmax_part{0.0f, -1});
    core_parallel::for_each_chunk_work(nb, n_threads, (uint64_t)L.n_in * L.width * n_cols,
                                       core_packed_linear::min_work_per_thread, [&](int b0, int b1) {
                                           core_packed_linear::run_blocks(L, mid, (size_t)W.Jh, n_cols, logits,
                                                                          (size_t)C, b0, b1);
                                           const int r0 = b0 * L.width, r1 = std::min(b1 * L.width, C);
                                           for (int c = 0; c < n_cols; c++) {
                                               const float* lg = logits + (size_t)c * C;
                                               int best_i = -1;
                                               float best = -INFINITY;
                                               for (int v = r0; v < r1; v++) {
                                                   if (lg[v] > best) {
                                                       best = lg[v];
                                                       best_i = v;
                                                   }
                                               }
                                               part[(size_t)c * nb + b0] = {best, best_i};
                                           }
                                       });
    for (int c = 0; c < n_cols; c++) {
        const gigaam_argmax_part* p = part.data() + (size_t)c * nb;
        int best_i = 0;
        float best = logits[(size_t)c * C];
        for (int b = 0; b < nb; b++) {
            if (p[b].i >= 0 && p[b].v > best) {
                best = p[b].v;
                best_i = p[b].i;
            }
        }
        tok[c] = best_i;
    }
}

// Single (proj_enc, pred_out) joint, for the C API.
static void gigaam_joint_step_cpu(const gigaam_decode_weights& W, const float* proj_enc, const float* pred_u,
                                  std::vector<float>& logits, int n_threads) {
    std::vector<float> pred_proj((size_t)W.Jh), mid((size_t)W.Jh);
    gigaam_linear(W, W.pred, pred_u, (size_t)W.H, 1, pred_proj.data(), (size_t)W.Jh, n_threads);
    gigaam_joint_hidden(W.Jh, proj_enc, pred_proj.data(), mid.data());
    logits.resize((size_t)W.C);
    gigaam_linear(W, W.out, mid.data(), (size_t)W.Jh, 1, logits.data(), (size_t)W.C, n_threads);
}

// ===========================================================================
// Greedy decoding
// ===========================================================================

struct gigaam_emitted {
    int id;
    int t_start;
    int t_end;
    float p;
};

// Frames the joint is evaluated for at once with one predictor state — the
// reference's own window (RNNTJoint.supports_frame_windows, 8 frames).
static constexpr int GIGAAM_JOINT_WINDOW = 8;

// RNNTGreedyDecoding.decode. Like the reference, the joint runs on a window
// of up to 8 frames with the current predictor state; the first non-blank
// frame emits, and the frames after it are evaluated again with the new
// state. That is the frame-by-frame greedy loop (at most max_symbols
// emissions per frame) computed in fewer, wider steps: every column is an
// independent dot product with the scalar loop's rounding, so each logit —
// and each emitted token — is the one the frame-by-frame loop produces.
// The encoder side of the joint is projected for all frames in one batch,
// and the predictor output and its projection are carried between emissions
// (the blueprint recomputes predict(last_label, dec_state) at the top of
// every inner iteration, but with (last_label, dec_state) unchanged that
// call is pure).
static std::vector<gigaam_emitted> gigaam_rnnt_decode(gigaam_context* ctx, const float* enc, int T_enc, int d_model) {
    gigaam_init_decode_weights(ctx);
    const auto& W = ctx->dec;
    const int blank_id = (int)ctx->model.hparams.blank_id;
    const int max_symbols = ctx->max_symbols > 0 ? ctx->max_symbols : 10;
    const int nt = gigaam_step_threads(ctx);
    // cblas keeps the frame-by-frame order (one sgemv per evaluated frame).
    const int window = W.use_blas ? 1 : GIGAAM_JOINT_WINDOW;

    std::vector<gigaam_emitted> emitted;
    if (T_enc <= 0)
        return emitted;

    std::vector<float> proj_e((size_t)T_enc * W.Jh);
    gigaam_linear(W, W.enc, enc, (size_t)d_model, T_enc, proj_e.data(), (size_t)W.Jh, ctx->n_threads);

    gigaam_lstm_state st;
    st.init(W.H);
    std::vector<float> pred_out, pred_proj((size_t)W.Jh);
    gigaam_predictor_step(W, nullptr, st, pred_out, nt); // predict(None, None)
    gigaam_linear(W, W.pred, pred_out.data(), (size_t)W.H, 1, pred_proj.data(), (size_t)W.Jh, nt);

    std::vector<float> mid((size_t)window * W.Jh), logits((size_t)window * W.C);
    std::vector<int> tok((size_t)window);
    std::vector<gigaam_argmax_part> part;
    int t = 0, repeats = 0;
    while (t < T_enc) {
        const int n = std::min(window, T_enc - t);
        for (int c = 0; c < n; c++)
            gigaam_joint_hidden(W.Jh, proj_e.data() + (size_t)(t + c) * W.Jh, pred_proj.data(),
                                mid.data() + (size_t)c * W.Jh);
        gigaam_joint_out(W, mid.data(), n, logits.data(), tok.data(), nt, part);

        int c = 0;
        while (c < n && tok[(size_t)c] == blank_id)
            c++;
        if (c == n) { // all blank: move past the window
            t += n;
            repeats = 0;
            continue;
        }
        t += c;
        repeats = c > 0 ? 1 : repeats + 1;
        const int id = tok[(size_t)c];

        // softmax probability of the emitted token (for the token/word
        // confidence fields; not used by the decode itself)
        const float* lg = logits.data() + (size_t)c * W.C;
        const float maxl = lg[id];
        float sum = 0.0f;
        for (int v = 0; v < W.C; v++)
            sum += expf(lg[v] - maxl);
        emitted.push_back({id, t, t + 1, 1.0f / sum});

        gigaam_predictor_step(W, &id, st, pred_out, nt);
        gigaam_linear(W, W.pred, pred_out.data(), (size_t)W.H, 1, pred_proj.data(), (size_t)W.Jh, nt);
        if (repeats >= max_symbols) { // max_symbols_per_step reached on this frame
            t++;
            repeats = 0;
        }
    }
    return emitted;
}

// CTCGreedyDecoding.decode: argmax, collapse repeats, drop blanks. The head
// runs on blocks of frames (one weight pass per four frames).
static std::vector<gigaam_emitted> gigaam_ctc_decode(gigaam_context* ctx, const float* enc, int T_enc, int d_model) {
    gigaam_init_decode_weights(ctx);
    const auto& W = ctx->dec;
    const int blank_id = (int)ctx->model.hparams.blank_id;
    const int chunk = W.use_blas ? 1 : 64;

    std::vector<gigaam_emitted> emitted;
    std::vector<float> logits((size_t)chunk * W.C);
    int prev = -1;
    for (int t0 = 0; t0 < T_enc; t0 += chunk) {
        const int n = std::min(chunk, T_enc - t0);
        gigaam_linear(W, W.ctc, enc + (size_t)t0 * d_model, (size_t)d_model, n, logits.data(), (size_t)W.C,
                      ctx->n_threads);
        for (int i = 0; i < n; i++) {
            const int t = t0 + i;
            const float* lg = logits.data() + (size_t)i * W.C;
            int tok = 0;
            float best = lg[0];
            for (int v = 1; v < W.C; v++) {
                if (lg[v] > best) {
                    best = lg[v];
                    tok = v;
                }
            }
            if (tok != blank_id && tok != prev) {
                float sum = 0.0f;
                for (int v = 0; v < W.C; v++)
                    sum += expf(lg[v] - best);
                emitted.push_back({tok, t, t + 1, 1.0f / sum});
            }
            prev = tok;
        }
    }
    return emitted;
}

// ===========================================================================
// Detokenization
// ===========================================================================

static std::string gigaam_piece(const gigaam_context* ctx, int id) {
    if (id < 0 || id >= (int)ctx->vocab.id_to_token.size())
        return std::string();
    std::string piece = ctx->vocab.id_to_token[(size_t)id];
    if (ctx->model.hparams.is_spm) {
        size_t pos = 0;
        while ((pos = piece.find("\xe2\x96\x81", pos)) != std::string::npos) {
            piece.replace(pos, 3, " ");
            pos += 1;
        }
    }
    return piece;
}

static std::string gigaam_detokenize(const gigaam_context* ctx, const std::vector<gigaam_emitted>& toks) {
    std::string text;
    for (const auto& t : toks)
        text += gigaam_piece(ctx, t.id);
    // SentencePiece emits a leading '▁' on the first word; charwise models
    // never start with a space. Either way, trim the edges.
    size_t b = text.find_first_not_of(' ');
    if (b == std::string::npos)
        return std::string();
    size_t e = text.find_last_not_of(' ');
    return text.substr(b, e - b + 1);
}

static void gigaam_group_words(const gigaam_context* ctx, const std::vector<gigaam_emitted>& toks, int frame_dur_cs,
                               int64_t t_offset_cs, std::vector<gigaam_word_data>& words) {
    std::string cur;
    int64_t t0 = 0, t1 = 0;
    float psum = 0.0f;
    int pn = 0;
    const bool spm = ctx->model.hparams.is_spm;

    auto flush = [&]() {
        if (cur.empty())
            return;
        gigaam_word_data w{};
        snprintf(w.text, sizeof(w.text), "%s", cur.c_str());
        w.t0 = t0;
        w.t1 = t1;
        w.p = pn ? psum / (float)pn : 0.0f;
        words.push_back(w);
        cur.clear();
        psum = 0.0f;
        pn = 0;
    };

    for (const auto& t : toks) {
        std::string piece = gigaam_piece(ctx, t.id);
        const bool starts_word = spm ? (!piece.empty() && piece[0] == ' ') : (piece == " ");
        if (starts_word)
            flush();
        // Charwise models emit the space as its own token; drop it so words
        // carry no leading blank.
        std::string body = piece;
        if (!body.empty() && body[0] == ' ')
            body.erase(0, 1);
        if (body.empty())
            continue;
        if (cur.empty())
            t0 = t_offset_cs + (int64_t)t.t_start * frame_dur_cs;
        cur += body;
        t1 = t_offset_cs + (int64_t)t.t_end * frame_dur_cs;
        psum += t.p;
        pn++;
    }
    flush();
}

// ===========================================================================
// Language hints (Multilingual-v2)
// ===========================================================================

// LanguageEmbedding._vector for a string hint, over `codes` (slot i + 1) and
// "auto" (slot 0). Parts are split on '-', trimmed and lowercased; "kz" is
// the checkpoint's alias of "kk". A mixture weighs its DISTINCT parts
// equally, aliases counted before they are resolved ("kk-kz-en" puts 2/3 on
// kk, like the reference's dict of raw tags).
//
// One addition: a part after the first that is not a checkpoint language
// but has the shape of a BCP-47 region subtag (two letters, or three digits)
// is dropped, so "en-US" is "en" and "pt-BR" is "pt" where the reference
// raises. A region code that is also a language code of the checkpoint
// ("fr-be": be is Belarusian; "ru-kz") stays a mixture, as in the reference.
//
// Returns false, with `err` set, when a part names no checkpoint language.
static bool gigaam_parse_language(const std::vector<std::string>& codes, int n_slots, const char* hint,
                                  std::vector<float>& weights, std::string& err) {
    auto trim_lower = [](std::string v) {
        const size_t a = v.find_first_not_of(" \t\r\n");
        const size_t b = v.find_last_not_of(" \t\r\n");
        v = a == std::string::npos ? std::string() : v.substr(a, b - a + 1);
        for (auto& c : v)
            c = (char)std::tolower((unsigned char)c);
        return v;
    };
    auto slot_of = [&](const std::string& code) -> int {
        if (code == "auto")
            return 0;
        const std::string c = code == "kz" ? "kk" : code;
        for (size_t i = 0; i < codes.size(); i++)
            if (codes[i] == c)
                return (int)i + 1;
        return -1;
    };
    auto is_region = [](const std::string& v) {
        if (v.size() == 2)
            return std::isalpha((unsigned char)v[0]) && std::isalpha((unsigned char)v[1]);
        return v.size() == 3 && std::isdigit((unsigned char)v[0]) && std::isdigit((unsigned char)v[1]) &&
               std::isdigit((unsigned char)v[2]);
    };

    const std::string all = trim_lower(hint && *hint ? hint : "auto");
    std::vector<std::string> parts;
    for (size_t pos = 0;;) {
        const size_t dash = all.find('-', pos);
        parts.push_back(trim_lower(all.substr(pos, dash == std::string::npos ? std::string::npos : dash - pos)));
        if (dash == std::string::npos)
            break;
        pos = dash + 1;
    }

    weights.assign((size_t)std::max(n_slots, (int)codes.size() + 1), 0.0f);
    std::vector<std::string> seen;
    for (size_t i = 0; i < parts.size(); i++) {
        const std::string& part = parts[i];
        if (std::find(seen.begin(), seen.end(), part) != seen.end())
            continue;
        const int slot = slot_of(part);
        if (slot < 0) {
            if (i > 0 && is_region(part))
                continue; // a region subtag: en-US -> en
            std::string known = "auto";
            for (const auto& c : codes)
                known += ", " + c;
            err = "'" + part + "' in language hint '" + all + "' is not a language of this model (" + known + ")";
            return false;
        }
        seen.push_back(part);
        weights[(size_t)slot] += 1.0f;
    }
    float sum = 0.0f;
    for (float w : weights)
        sum += w;
    for (auto& w : weights)
        w /= sum;
    return true;
}

// The hint's embedding: sum over slots of weight * table row.
static void gigaam_language_embedding(const gigaam_model& m, const std::vector<float>& weights,
                                      std::vector<float>& emb) {
    emb.assign((size_t)m.lang_dim, 0.0f);
    for (int s = 0; s < m.lang_slots && s < (int)weights.size(); s++) {
        if (weights[(size_t)s] == 0.0f)
            continue;
        const float* row = m.lang_table.data() + (size_t)s * m.lang_dim;
        for (int d = 0; d < m.lang_dim; d++)
            emb[(size_t)d] += weights[(size_t)s] * row[d];
    }
}

// ===========================================================================
// Public API
// ===========================================================================

extern "C" struct gigaam_context_params gigaam_context_default_params(void) {
    gigaam_context_params p;
    p.n_threads = 4;
    p.use_flash = false;
    p.verbosity = 1;
    p.use_gpu = false;
    return p;
}

extern "C" struct gigaam_context* gigaam_init_from_file(const char* path_model, struct gigaam_context_params params) {
    auto* ctx = new gigaam_context();
    ctx->params = params;
    ctx->n_threads = params.n_threads > 0 ? params.n_threads : 4;

    ctx->backend_cpu = core_cpu_backend::init();
    ctx->backend = params.use_gpu ? crispasr_init_gpu_backend(params.n_threads) : nullptr;
    if (!ctx->backend)
        ctx->backend = ctx->backend_cpu;
    // Apply n_threads to both CPU instances (crispasr_init_gpu_backend() can
    // return a CPU backend of its own on a machine without a GPU); otherwise
    // the encoder runs on ggml's default of 4 threads whatever -t says.
    core_cpu_backend::set_n_threads(ctx->backend_cpu, ctx->n_threads);
    if (core_cpu_backend::is_cpu(ctx->backend))
        core_cpu_backend::set_n_threads(ctx->backend, ctx->n_threads);
    if (params.verbosity > 0)
        fprintf(stderr, "gigaam: backend = %s\n", ggml_backend_name(ctx->backend));

    ctx->compute_meta.resize(16 * 1024 * 1024);

    if (!gigaam_load_model(ctx->model, ctx->vocab, path_model, ctx->backend)) {
        fprintf(stderr, "gigaam: failed to load model from '%s'\n", path_model);
        gigaam_free(ctx);
        return nullptr;
    }
    ctx->max_symbols = (int)ctx->model.hparams.max_symbols;
    if (ctx->model.lang_dim > 0 && gigaam_set_language(ctx, ctx->model.hparams.lang_default.c_str()) != 0) {
        gigaam_free(ctx);
        return nullptr;
    }

    // The conv pointwise weights ship as 3D (1, d, 2d) tensors, which
    // crispasr-quantize's 2D-only rule skips — repack them to Q8_0 when the
    // rest of the model is quantized (issue #81).
    {
        std::vector<core_conformer::BlockWeights*> layers;
        layers.reserve(ctx->model.enc.size());
        for (auto& e : ctx->model.enc)
            layers.push_back(&e);
        const bool quantized = !ctx->model.enc.empty() && ctx->model.enc[0].attn_q_w &&
                               ggml_is_quantized(ctx->model.enc[0].attn_q_w->type);
        core_conformer::repack_conv_pw_q8(layers, ctx->backend, quantized, ctx->model.pw_q8, "gigaam");
    }

    return ctx;
}

extern "C" void gigaam_free(struct gigaam_context* ctx) {
    if (!ctx)
        return;
    if (ctx->sched)
        ggml_backend_sched_free(ctx->sched);
    ctx->model.pw_q8.free();
    if (ctx->model.buf)
        core_gguf::release_weight_buffer(ctx->model.buf);
    if (ctx->model.buf_plain)
        core_gguf::release_weight_buffer(ctx->model.buf_plain);
    if (ctx->model.ctx)
        ggml_free(ctx->model.ctx);
    if (ctx->backend_cpu && ctx->backend_cpu != ctx->backend)
        ggml_backend_free(ctx->backend_cpu);
    if (ctx->backend)
        ggml_backend_free(ctx->backend);
    delete ctx;
}

extern "C" void gigaam_result_free(struct gigaam_result* r) {
    if (!r)
        return;
    free(r->text);
    free(r->tokens);
    free(r->words);
    free(r);
}

extern "C" struct gigaam_result* gigaam_transcribe_ex(struct gigaam_context* ctx, const float* samples, int n_samples,
                                                      int64_t t_offset_cs) {
    if (!ctx || !samples || n_samples <= 0)
        return nullptr;

    int T_mel = 0;
    std::vector<float> mel;
    {
        gigaam_bench_stage _b("mel");
        mel = gigaam_compute_mel_impl(ctx, samples, n_samples, T_mel);
    }
    if (mel.empty() || T_mel <= 0)
        return nullptr;

    std::vector<float> enc;
    int T_enc = 0, d_model = 0;
    {
        gigaam_bench_stage _b("encoder");
        if (!gigaam_run_encoder_impl(ctx, mel.data(), (int)ctx->model.hparams.n_mels, T_mel, enc, T_enc, d_model,
                                     nullptr, 0))
            return nullptr;
    }
    if (T_enc <= 0)
        return nullptr;

    std::vector<gigaam_emitted> emitted;
    {
        gigaam_bench_stage _b(ctx->model.hparams.is_rnnt ? "rnnt_decode" : "ctc_decode");
        emitted = ctx->model.hparams.is_rnnt ? gigaam_rnnt_decode(ctx, enc.data(), T_enc, d_model)
                                             : gigaam_ctc_decode(ctx, enc.data(), T_enc, d_model);
    }

    auto* r = (gigaam_result*)calloc(1, sizeof(gigaam_result));
    if (!r)
        return nullptr;
    const std::string text = gigaam_detokenize(ctx, emitted);
    r->text = strdup(text.c_str());

    const int frame_dur_cs = (int)ctx->model.hparams.frame_dur_cs;
    r->n_tokens = (int)emitted.size();
    if (r->n_tokens > 0) {
        r->tokens = (gigaam_token_data*)calloc((size_t)r->n_tokens, sizeof(gigaam_token_data));
        for (int i = 0; i < r->n_tokens; i++) {
            auto& td = r->tokens[i];
            td.id = emitted[(size_t)i].id;
            td.t0 = t_offset_cs + (int64_t)emitted[(size_t)i].t_start * frame_dur_cs;
            td.t1 = t_offset_cs + (int64_t)emitted[(size_t)i].t_end * frame_dur_cs;
            td.p = emitted[(size_t)i].p;
            snprintf(td.text, sizeof(td.text), "%s", gigaam_piece(ctx, td.id).c_str());
        }
    }

    std::vector<gigaam_word_data> words;
    gigaam_group_words(ctx, emitted, frame_dur_cs, t_offset_cs, words);
    r->n_words = (int)words.size();
    if (r->n_words > 0) {
        r->words = (gigaam_word_data*)malloc((size_t)r->n_words * sizeof(gigaam_word_data));
        memcpy(r->words, words.data(), (size_t)r->n_words * sizeof(gigaam_word_data));
    }
    return r;
}

extern "C" char* gigaam_transcribe(struct gigaam_context* ctx, const float* samples, int n_samples) {
    gigaam_result* r = gigaam_transcribe_ex(ctx, samples, n_samples, 0);
    if (!r)
        return nullptr;
    char* text = r->text;
    r->text = nullptr;
    gigaam_result_free(r);
    return text;
}

extern "C" int gigaam_n_vocab(struct gigaam_context* ctx) {
    return ctx ? (int)ctx->vocab.id_to_token.size() : 0;
}

extern "C" int gigaam_blank_id(struct gigaam_context* ctx) {
    return ctx ? (int)ctx->model.hparams.blank_id : 0;
}

extern "C" const char* gigaam_token_to_str(struct gigaam_context* ctx, int token_id) {
    if (!ctx || token_id < 0 || token_id >= (int)ctx->vocab.id_to_token.size())
        return "";
    return ctx->vocab.id_to_token[(size_t)token_id].c_str();
}

extern "C" int gigaam_frame_dur_cs(struct gigaam_context* ctx) {
    return ctx ? (int)ctx->model.hparams.frame_dur_cs : 0;
}
extern "C" int gigaam_n_mels(struct gigaam_context* ctx) {
    return ctx ? (int)ctx->model.hparams.n_mels : 0;
}
extern "C" int gigaam_sample_rate(struct gigaam_context* ctx) {
    return ctx ? (int)ctx->model.hparams.sample_rate : 0;
}
extern "C" int gigaam_d_model(struct gigaam_context* ctx) {
    return ctx ? (int)ctx->model.hparams.d_model : 0;
}
extern "C" int gigaam_n_layers(struct gigaam_context* ctx) {
    return ctx ? (int)ctx->model.hparams.n_layers : 0;
}
extern "C" int gigaam_is_rnnt(struct gigaam_context* ctx) {
    return ctx && ctx->model.hparams.is_rnnt ? 1 : 0;
}
extern "C" int gigaam_is_spm(struct gigaam_context* ctx) {
    return ctx && ctx->model.hparams.is_spm ? 1 : 0;
}
extern "C" int gigaam_is_zapformer(struct gigaam_context* ctx) {
    return ctx && ctx->model.hparams.zapformer ? 1 : 0;
}

extern "C" int gigaam_est_enc_frames(struct gigaam_context* ctx, int n_samples) {
    if (!ctx || n_samples <= 0)
        return 0;
    const auto& hp = ctx->model.hparams;
    const int T_mel = n_samples >= (int)hp.win_length ? (n_samples - (int)hp.win_length) / (int)hp.hop_length + 1 : 0;
    return hp.zapformer ? gigaam_zap_frames(T_mel) : gigaam_subsampled_len(hp, T_mel);
}

extern "C" void gigaam_set_max_symbols(struct gigaam_context* ctx, int max_symbols) {
    if (!ctx)
        return;
    ctx->max_symbols = max_symbols > 0 ? max_symbols : (int)ctx->model.hparams.max_symbols;
}

extern "C" int gigaam_n_languages(struct gigaam_context* ctx) {
    return ctx && ctx->model.lang_dim > 0 ? (int)ctx->model.hparams.lang_codes.size() : 0;
}

extern "C" const char* gigaam_language_code(struct gigaam_context* ctx, int i) {
    if (!ctx || i < 0 || i >= gigaam_n_languages(ctx))
        return nullptr;
    return ctx->model.hparams.lang_codes[(size_t)i].c_str();
}

extern "C" const char* gigaam_get_language(struct gigaam_context* ctx) {
    return ctx && ctx->model.lang_dim > 0 ? ctx->lang_hint.c_str() : nullptr;
}

extern "C" int gigaam_set_language(struct gigaam_context* ctx, const char* language) {
    if (!ctx)
        return -1;
    const auto& m = ctx->model;
    if (m.lang_dim == 0)
        return 0; // v3 / v4: no language input, nothing to steer
    const std::string hint = language && *language ? language : "auto";
    if (hint == ctx->lang_hint && !ctx->lang_emb.empty())
        return 0;
    std::vector<float> weights;
    std::string err;
    if (!gigaam_parse_language(m.hparams.lang_codes, m.lang_slots, hint.c_str(), weights, err)) {
        fprintf(stderr, "gigaam: %s\n", err.c_str());
        return -1;
    }
    gigaam_language_embedding(m, weights, ctx->lang_emb);
    ctx->lang_hint = hint;
    return 0;
}

extern "C" int gigaam_check_language_file(const char* path, const char* language) {
    if (!path || !*path)
        return -1;
    gguf_context* gctx = core_gguf::open_metadata(path);
    if (!gctx)
        return -1;
    const std::vector<std::string> codes = core_gguf::kv_str_array(gctx, "gigaam.lang.codes");
    core_gguf::free_metadata(gctx);
    if (codes.empty())
        return -1;
    std::vector<float> weights;
    std::string err;
    return gigaam_parse_language(codes, (int)codes.size() + 1, language, weights, err) ? 1 : 0;
}

// ---- Stage entry points ----

extern "C" float* gigaam_compute_mel(struct gigaam_context* ctx, const float* samples, int n_samples, int* out_n_mels,
                                     int* out_T_mel) {
    if (!ctx || !samples || n_samples <= 0)
        return nullptr;
    int T_mel = 0;
    std::vector<float> mel = gigaam_compute_mel_impl(ctx, samples, n_samples, T_mel);
    if (mel.empty() || T_mel <= 0)
        return nullptr;
    auto* out = (float*)malloc(mel.size() * sizeof(float));
    if (!out)
        return nullptr;
    memcpy(out, mel.data(), mel.size() * sizeof(float));
    if (out_n_mels)
        *out_n_mels = (int)ctx->model.hparams.n_mels;
    if (out_T_mel)
        *out_T_mel = T_mel;
    return out;
}

extern "C" float* gigaam_run_encoder(struct gigaam_context* ctx, const float* mel, int n_mels, int T_mel,
                                     int* out_T_enc, int* out_d_model) {
    if (!ctx || !mel || T_mel <= 0)
        return nullptr;
    std::vector<float> enc;
    int T_enc = 0, d_model = 0;
    if (!gigaam_run_encoder_impl(ctx, mel, n_mels, T_mel, enc, T_enc, d_model, nullptr, 0))
        return nullptr;
    auto* out = (float*)malloc(enc.size() * sizeof(float));
    if (!out)
        return nullptr;
    memcpy(out, enc.data(), enc.size() * sizeof(float));
    if (out_T_enc)
        *out_T_enc = T_enc;
    if (out_d_model)
        *out_d_model = d_model;
    return out;
}

extern "C" int gigaam_run_encoder_dump(struct gigaam_context* ctx, const float* mel, int n_mels, int T_mel, float** out,
                                       int out_count, int* out_T_enc, int* out_d_model) {
    if (!ctx || !mel || T_mel <= 0 || !out || out_count <= 0)
        return 1;
    std::vector<float> enc;
    int T_enc = 0, d_model = 0;
    if (!gigaam_run_encoder_impl(ctx, mel, n_mels, T_mel, enc, T_enc, d_model, out, out_count))
        return 1;
    if (out_T_enc)
        *out_T_enc = T_enc;
    if (out_d_model)
        *out_d_model = d_model;
    return 0;
}

extern "C" float* gigaam_ctc_log_probs(struct gigaam_context* ctx, const float* enc_frames, int T_enc, int d_model,
                                       int* out_n_classes) {
    if (!ctx || !enc_frames || T_enc <= 0 || ctx->model.hparams.is_rnnt)
        return nullptr;
    gigaam_init_decode_weights(ctx);
    const auto& W = ctx->dec;
    auto* out = (float*)malloc((size_t)T_enc * W.C * sizeof(float));
    if (!out)
        return nullptr;
    gigaam_linear(W, W.ctc, enc_frames, (size_t)d_model, T_enc, out, (size_t)W.C, ctx->n_threads);
    for (int t = 0; t < T_enc; t++) {
        float* row = out + (size_t)t * W.C;
        // CTCHead ends in log_softmax; reproduce it so the values (not just
        // the argmax) match the reference dump.
        float mx = row[0];
        for (int v = 1; v < W.C; v++)
            mx = std::max(mx, row[v]);
        double sum = 0.0;
        for (int v = 0; v < W.C; v++)
            sum += exp((double)row[v] - mx);
        const float lse = mx + (float)log(sum);
        for (int v = 0; v < W.C; v++)
            row[v] -= lse;
    }
    if (out_n_classes)
        *out_n_classes = W.C;
    return out;
}

extern "C" float* gigaam_joint_project_encoder(struct gigaam_context* ctx, const float* enc_frames, int T_enc,
                                               int d_model, int* out_joint_hidden) {
    if (!ctx || !enc_frames || T_enc <= 0 || !ctx->model.hparams.is_rnnt)
        return nullptr;
    gigaam_init_decode_weights(ctx);
    const auto& W = ctx->dec;
    auto* out = (float*)malloc((size_t)T_enc * W.Jh * sizeof(float));
    if (!out)
        return nullptr;
    gigaam_linear(W, W.enc, enc_frames, (size_t)d_model, T_enc, out, (size_t)W.Jh, ctx->n_threads);
    if (out_joint_hidden)
        *out_joint_hidden = W.Jh;
    return out;
}

extern "C" float* gigaam_predictor_initial(struct gigaam_context* ctx, int* out_pred_hidden) {
    if (!ctx || !ctx->model.hparams.is_rnnt)
        return nullptr;
    gigaam_init_decode_weights(ctx);
    const auto& W = ctx->dec;
    gigaam_lstm_state st;
    st.init(W.H);
    std::vector<float> pred_out;
    gigaam_predictor_step(W, nullptr, st, pred_out, 1);
    auto* out = (float*)malloc((size_t)W.H * sizeof(float));
    if (!out)
        return nullptr;
    memcpy(out, pred_out.data(), (size_t)W.H * sizeof(float));
    if (out_pred_hidden)
        *out_pred_hidden = W.H;
    return out;
}

extern "C" float* gigaam_joint_step(struct gigaam_context* ctx, const float* proj_enc, const float* pred_out,
                                    int* out_num_classes) {
    if (!ctx || !proj_enc || !pred_out || !ctx->model.hparams.is_rnnt)
        return nullptr;
    gigaam_init_decode_weights(ctx);
    const auto& W = ctx->dec;
    std::vector<float> logits;
    gigaam_joint_step_cpu(W, proj_enc, pred_out, logits, 1);
    auto* out = (float*)malloc((size_t)W.C * sizeof(float));
    if (!out)
        return nullptr;
    memcpy(out, logits.data(), (size_t)W.C * sizeof(float));
    if (out_num_classes)
        *out_num_classes = W.C;
    return out;
}
