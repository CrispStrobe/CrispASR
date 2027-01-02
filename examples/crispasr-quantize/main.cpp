// crispasr-quantize — GGUF tensor re-quantization tool.
//
// Takes any GGUF model (whisper, parakeet, canary, cohere, voxtral, qwen3,
// granite, wav2vec2, …) and re-quantizes all eligible tensors to the
// target ggml_ftype, preserving metadata and non-quantizable tensors
// (norms, positional embeddings, biases, small tables) in their
// original types. The logic is model-agnostic — it just iterates the
// GGUF tensor list and calls ggml_quantize_chunk on each float tensor.
//
// Historically lived in examples/cohere-main/cohere-quantize.cpp; moved
// here when the per-model CLIs were consolidated into crispasr.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "common.h"
#include "common-ggml.h"
#include "../../src/nemotron_fa_quantization.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <regex>
#include <string>
#include <system_error>
#include <utility>
#include <vector>
#include <thread>
#include <cmath>

// Per-tensor importance vectors loaded from an importance-matrix (imatrix)
// GGUF file. Keyed by weight name; value length == n_cols (ne[0]).
// importance[c] = sum_of_squares[c] / count, i.e. the mean activation energy
// seen in column c over a calibration run. Passed straight to
// ggml_quantize_chunk, which uses it to minimise *activation-weighted* error
// for k-quants / IQ-quants instead of plain L2 — the same mechanism as
// llama.cpp's `llama-imatrix`. Ported from CrispEmbed tools/quantize.cpp.
//
// File format (a GGUF produced by a calibration run): one F32 tensor per
// weight, name == the weight's tensor name, holding the per-column
// sum-of-squares, plus a `count.<name>` u64 metadata key holding the sample
// count. importance[c] = sum_of_squares[c] / count. When empty /
// shape-mismatched we fall back to unweighted quantization, so `--imatrix` is
// always safe to pass. (An importance-matrix *producer* — a calibration pass
// that emits this file — is not yet in CrispASR; see PLAN.md §llama.cpp
// comparison Tier-1. This is the consumer side, ported from CrispEmbed.)
static std::map<std::string, std::vector<float>> g_imatrix;

static bool crispasr_load_imatrix(const std::string& path) {
    struct ggml_context* ctx = nullptr;
    struct gguf_init_params p = {/*no_alloc*/ false, /*ctx*/ &ctx};
    struct gguf_context* g = gguf_init_from_file(path.c_str(), p);
    if (!g) {
        fprintf(stderr, "imatrix: failed to open '%s'\n", path.c_str());
        return false;
    }
    const int64_t nt = gguf_get_n_tensors(g);
    int loaded = 0;
    for (int64_t i = 0; i < nt; i++) {
        const char* name = gguf_get_tensor_name(g, i);
        struct ggml_tensor* t = ggml_get_tensor(ctx, name);
        if (!t || t->type != GGML_TYPE_F32)
            continue;
        const int64_t ne0 = t->ne[0];
        const float* d = (const float*)t->data;
        std::string ck = std::string("count.") + name;
        int64_t kid = gguf_find_key(g, ck.c_str());
        uint64_t count = (kid >= 0) ? gguf_get_val_u64(g, kid) : 0;
        if (count == 0)
            continue;
        std::vector<float> imp((size_t)ne0);
        const double inv = 1.0 / (double)count;
        for (int64_t c = 0; c < ne0; c++)
            imp[c] = (float)((double)d[c] * inv);
        g_imatrix[name] = std::move(imp);
        loaded++;
    }
    gguf_free(g);
    ggml_free(ctx);
    fprintf(stderr, "imatrix: loaded importance vectors for %d tensors from '%s'\n", loaded, path.c_str());
    return loaded > 0;
}

// Per-tensor type overrides from --tensor-type <regex>=<type> (repeatable).
// First matching rule wins; applied AFTER the arch guards, so it can force a
// guarded tensor to quantize, pin a body tensor higher, or keep something at
// F16 — the llama.cpp `--tensor-type` mechanism. Value may be f16/f32 or any
// quant type below.
static std::vector<std::pair<std::regex, ggml_type>> g_type_overrides;
static std::vector<std::string> g_type_override_src; // original "regex=type" text, for logs

static ggml_type crispasr_parse_type_name(const std::string& s) {
    static const std::map<std::string, ggml_type> M = {
        {"f32", GGML_TYPE_F32},       {"f16", GGML_TYPE_F16},       {"q4_0", GGML_TYPE_Q4_0}, {"q4_1", GGML_TYPE_Q4_1},
        {"q5_0", GGML_TYPE_Q5_0},     {"q5_1", GGML_TYPE_Q5_1},     {"q8_0", GGML_TYPE_Q8_0}, {"q2_k", GGML_TYPE_Q2_K},
        {"q3_k", GGML_TYPE_Q3_K},     {"q4_k", GGML_TYPE_Q4_K},     {"q5_k", GGML_TYPE_Q5_K}, {"q6_k", GGML_TYPE_Q6_K},
        {"iq4_nl", GGML_TYPE_IQ4_NL}, {"iq4_xs", GGML_TYPE_IQ4_XS},
    };
    auto it = M.find(s);
    return it == M.end() ? GGML_TYPE_COUNT : it->second;
}

// Return `want` if it tiles `ncols`, else a compatible smaller-block fallback,
// else GGML_TYPE_COUNT (can't quantize this row width).
static ggml_type crispasr_row_fit(ggml_type want, int64_t ncols) {
    if (ncols % ggml_blck_size(want) == 0)
        return want;
    ggml_type fb = GGML_TYPE_COUNT;
    switch (want) {
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q4_K:
        fb = GGML_TYPE_Q4_0;
        break;
    case GGML_TYPE_Q5_K:
        fb = GGML_TYPE_Q5_0;
        break;
    case GGML_TYPE_Q6_K:
        fb = GGML_TYPE_Q8_0;
        break;
    case GGML_TYPE_IQ4_XS:
        fb = GGML_TYPE_IQ4_NL;
        break;
    case GGML_TYPE_IQ4_NL:
        fb = GGML_TYPE_Q4_0;
        break;
    default:
        break;
    }
    return (fb != GGML_TYPE_COUNT && ncols % ggml_blck_size(fb) == 0) ? fb : GGML_TYPE_COUNT;
}

static int g_threads = std::max(1, (int)std::thread::hardware_concurrency());

// ggml_quantize_chunk on all threads. Each row is quantized by itself, so the bytes do not depend on their number.
static size_t quantize_rows(ggml_type type, const float* src, uint8_t* dst, int64_t rows, int64_t n_per_row,
                            const float* imatrix) {
    const int n = (int)std::min<int64_t>(g_threads, rows);
    ggml_quantize_init(type);
    std::vector<size_t> written((size_t)n, 0);
    auto part = [&](int i) {
        const int64_t first = rows * i / n, last = rows * (i + 1) / n;
        written[i] = ggml_quantize_chunk(type, src, dst, first * n_per_row, last - first, n_per_row, imatrix);
    };
    std::vector<std::thread> threads;
    threads.reserve((size_t)n);
    int started = 1;
    try {
        for (; started < n; started++)
            threads.emplace_back(part, started);
    } catch (const std::system_error&) {
        // No more threads, for example under a memory limit: this one does the rest.
    }
    part(0);
    for (int i = started; i < n; i++)
        part(i);
    for (std::thread& t : threads)
        t.join();
    size_t sum = 0;
    for (const size_t w : written)
        sum += w;
    return sum;
}

static bool crispasr_model_quantize(const std::string& fname_inp, const std::string& fname_out, ggml_ftype ftype,
                                    bool requested_imatrix) {
    // Compare file identities, not path strings: symlinks and hardlinks can name
    // the input too. Reject before opening output with truncation.
    std::error_code path_error;
    const bool output_exists = std::filesystem::exists(fname_out, path_error);
    if (!path_error && output_exists) {
        const bool same_file = std::filesystem::equivalent(fname_inp, fname_out, path_error);
        if (same_file) {
            fprintf(stderr, "%s: input and output refer to the same file; choose a different output path\n", __func__);
            return false;
        }
    }
    if (path_error) {
        fprintf(stderr, "%s: cannot check input/output file identities: %s\n", __func__, path_error.message().c_str());
        return false;
    }

    ggml_type qtype = GGML_TYPE_F32;

    switch (ftype) {
    case GGML_FTYPE_MOSTLY_Q4_0:
        qtype = GGML_TYPE_Q4_0;
        break;
    case GGML_FTYPE_MOSTLY_Q4_1:
        qtype = GGML_TYPE_Q4_1;
        break;
    case GGML_FTYPE_MOSTLY_Q5_0:
        qtype = GGML_TYPE_Q5_0;
        break;
    case GGML_FTYPE_MOSTLY_Q5_1:
        qtype = GGML_TYPE_Q5_1;
        break;
    case GGML_FTYPE_MOSTLY_Q8_0:
        qtype = GGML_TYPE_Q8_0;
        break;
    case GGML_FTYPE_MOSTLY_Q2_K:
        qtype = GGML_TYPE_Q2_K;
        break;
    case GGML_FTYPE_MOSTLY_Q3_K:
        qtype = GGML_TYPE_Q3_K;
        break;
    case GGML_FTYPE_MOSTLY_Q4_K:
        qtype = GGML_TYPE_Q4_K;
        break;
    case GGML_FTYPE_MOSTLY_Q5_K:
        qtype = GGML_TYPE_Q5_K;
        break;
    case GGML_FTYPE_MOSTLY_Q6_K:
        qtype = GGML_TYPE_Q6_K;
        break;
    // IQ4_NL / IQ4_XS: 4-bit non-linear codebook quants. A/B on CrispEmbed
    // beat Q4_K on both quality and size for the same bit budget (they use a
    // shared non-linear value map + super-block scale). IQ4_XS uses 256-wide
    // super-blocks; IQ4_NL is the 32-wide legacy-block variant used as the
    // row-width fallback below. Both benefit most with an --imatrix.
    case GGML_FTYPE_MOSTLY_IQ4_NL:
        qtype = GGML_TYPE_IQ4_NL;
        break;
    case GGML_FTYPE_MOSTLY_IQ4_XS:
        qtype = GGML_TYPE_IQ4_XS;
        break;
    default:
        fprintf(stderr, "%s: unsupported quantization type %d\n", __func__, ftype);
        return false;
    }

    printf("%s: loading model from '%s'\n", __func__, fname_inp.c_str());

    struct ggml_context* ctx_in_ggml = nullptr;
    struct gguf_init_params params = {};
    params.no_alloc = true;
    params.ctx = &ctx_in_ggml;
    struct gguf_context* ctx_in = gguf_init_from_file(fname_inp.c_str(), params);
    if (!ctx_in || !ctx_in_ggml) {
        fprintf(stderr, "%s: failed to load model from '%s'\n", __func__, fname_inp.c_str());
        return false;
    }

    struct gguf_context* ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, ctx_in);
    gguf_set_val_u32(ctx_out, "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_u32(ctx_out, "general.file_type", ftype);

    // Detect architecture for arch-specific quantization rules
    std::string arch;
    {
        int key = gguf_find_key(ctx_in, "general.architecture");
        if (key >= 0 && gguf_get_kv_type(ctx_in, key) == GGUF_TYPE_STRING)
            arch = gguf_get_val_str(ctx_in, key);
    }
    std::string piper_frontend;
    if (arch == "piper") {
        int key = gguf_find_key(ctx_in, "piper.frontend");
        if (key >= 0 && gguf_get_kv_type(ctx_in, key) == GGUF_TYPE_STRING)
            piper_frontend = gguf_get_val_str(ctx_in, key);
    }
    // The pinned Nemotron FA reference recipe is deliberately stricter than
    // the generic rules: only the 128 encoder matrices change, no overrides
    // or re-quantization, no unsupported row fallback or precision floors.
    const bool is_nemotron_fa = arch == "nemotron-fa-reference";
    if (is_nemotron_fa || arch == "nemotron-fa-hybrid-reference") {
        using namespace nemotron_fa;
        auto reject_reference = [&]() {
            fprintf(stderr, "%s: expected pinned F32 Nemotron FA input, Q8_0 or Q4_K, and no overrides/imatrix\n",
                    __func__);
            gguf_free(ctx_out);
            gguf_free(ctx_in);
            ggml_free(ctx_in_ggml);
            return false;
        };
        const int rev = gguf_find_key(ctx_in, "nemotron-fa-reference.source_revision");
        if (!is_nemotron_fa || (qtype != GGML_TYPE_Q8_0 && qtype != GGML_TYPE_Q4_K) || !g_type_overrides.empty() ||
            requested_imatrix || gguf_find_key(ctx_in, encoder_quantization_key) >= 0 || rev < 0 ||
            gguf_get_kv_type(ctx_in, rev) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(ctx_in, rev)) != "9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1")
            return reject_reference();
        int eligible = 0;
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx_in); ++i) {
            const char* name = gguf_get_tensor_name(ctx_in, i);
            auto* t = ggml_get_tensor(ctx_in_ggml, name);
            const auto shape = encoder_quant_matrix(name);
            ggml_type expected = GGML_TYPE_F32;
            if (std::string_view(name) == "tokenizer.model_proto")
                expected = GGML_TYPE_I8;
            else if (std::string_view(name) == "adapter.upsample_factor")
                expected = GGML_TYPE_I64;
            if (!t || t->type != expected)
                return reject_reference();
            if (shape.in) {
                if (ggml_n_dims(t) != 2 || t->ne[0] != shape.in || t->ne[1] != shape.out ||
                    shape.in % ggml_blck_size(qtype) != 0)
                    return reject_reference();
                ++eligible;
            }
        }
        if (eligible != encoder_quant_matrix_count)
            return reject_reference();
        gguf_set_val_str(ctx_out, encoder_quantization_key,
                         qtype == GGML_TYPE_Q8_0 ? encoder_q8_recipe : encoder_q4_recipe);
    }
    const bool is_firered = (arch.find("firered") != std::string::npos);
    const bool is_nemotron_h_moe = (arch == "nemotron_h_moe");
    const bool is_ecapa = (arch.find("ecapa") != std::string::npos);
    // DAC-44kHz: pure convolutional audio codec (Descript Audio Codec).
    // ALL weight tensors store the kernel_size as ne[0] (ggml conv layout:
    // [K, IC, OC] where K ≤ 16) and the codebook embeddings have ne[0]=8.
    // Neither satisfies the minimum block-size requirement (Q8_0: 32,
    // Q4_K: 256). This model cannot be compressed via block quantization.
    const bool is_dac = (arch.find("dac") != std::string::npos);
    if (is_dac) {
        fprintf(stderr,
                "%s: WARNING — architecture '%s' is a convolutional audio codec.\n"
                "  All weight tensors use kernel-size as ne[0] (≤16 elements), which\n"
                "  is below the minimum block size for any GGUF quant type (Q8_0: 32,\n"
                "  Q4_K: 256). Zero tensors will be quantized; the output file will be\n"
                "  the same size as the input. This model cannot be meaningfully\n"
                "  compressed via GGUF block quantization.\n",
                __func__, arch.c_str());
    }
    // CREPE (pitch/F0, 6× conv1d + one dense classifier). Only `conv*.weight`
    // and `classifier.weight` are quantizable. Everything else is a per-channel
    // affine parameter — `conv*.bias`, `conv*_BN.scale`, `conv*_BN.offset`,
    // `classifier.bias` — and MUST stay F32: the relu sits BEFORE the BN, so
    // the BN ships as a standalone affine that is applied once per channel per
    // frame. Rounding those is a direct multiplicative error on the whole
    // channel, which is exactly what corrupts BN-style folds.
    //
    // The conv weights are 3D in ggml conv layout (K, IC, OC), so the 2D-only
    // `ok_dims` rule would otherwise skip them entirely.
    //
    // Block-size geometry — the thing to get right here. `src/crepe.cpp`
    // consumes each kernel as `ggml_reshape_2d(w, ne[0]*ne[1], ne[2])`, i.e.
    // (K*IC, OC), so it is tempting to quantize at row = K*IC. Don't: the GGUF
    // loader validates the DECLARED ne[0] against the block size
    // (ggml/src/gguf.cpp:671), so a file quantized at K*IC but still declaring
    // ne=(K, IC, OC) is rejected at load. We therefore quantize at ne[0] = K.
    // That is layout-safe — blocks are contiguous and K is a multiple of 32, so
    // the runtime reshape to (K*IC, OC) reinterprets exactly the same block
    // stream — and it makes the row-fit fallback below the load-bearing rule:
    //
    //   conv1       ne[0] = 512  -> Q8_0 ok, Q4_K ok (2 super-blocks)
    //   conv2..6    ne[0] =  64  -> Q8_0 ok, Q4_K NO -> falls back to Q4_0
    //   classifier  ne[0] = 256 (tiny) / 2048 (full), 2D -> both ok
    //
    // So conv1 is NOT the problem tensor despite IC=1: K=512 divides both block
    // sizes cleanly. The 64-tap conv2..6 kernels are what Q4_K cannot tile, and
    // a "q4_k" CREPE is really Q4_K on conv1+classifier and Q4_0 on conv2..6.
    // Getting true Q4_K on conv2..6 would mean writing them reshaped to 2D
    // (K*IC, OC) the way `pw_conv3d` does below, which also needs src/crepe.cpp
    // to stop deriving the im2col geometry from the kernel's own shape.
    const bool is_crepe = (arch == "crepe");
    const bool is_tabcnn = (arch == "tabcnn");
    // Cohere Transcribe 2: the word timestamp (CTC) head and the word boundary head stay at source
    // precision, as upstream keeps them in fp32 (_keep_in_fp32_modules); they are ~12 M params and
    // decide word times on frame-level near-ties.
    const bool is_cohere_v2 = (arch == "cohere-transcribe-v2");

    // Mini BS RoFormer V2.5 shares one complex-mask decoder across all four
    // stems. Keep its spectral input projections and mask/gate heads at source
    // precision; quantization error there directly changes the complex mask.
    // The axial encoder is the bulk Q4_K path. Pooling and temporal grouping /
    // ungrouping get a Q8_0 floor below, preserving the stem-conditioning and
    // reconstruction bottlenecks. Explicit --tensor-type rules still win for
    // measured calibration sweeps; this policy itself is not a quality claim.
    const bool is_mini_bs_roformer = (arch == "mini-bs-roformer");

    // Inworld Voice Isolator (#602): the per-band spectral encoders and the
    // per-band decoder heads (which emit the complex mask/residual directly)
    // stay at source precision, as do the host-read decoder condition and
    // look-ahead embedding. Only the dual-path backbone (attention, FFN, Mamba
    // projections) is quantized.
    const bool is_voice_isolator = (arch == "voice-isolator");

    // SCNet matrices include flattened convolution kernels and recurrent gates.
    // Q4_K rows that cannot fit its 256-value blocks use Q8_0, never the
    // unrelated legacy Q4_0 format. Sub-32-wide rows retain source precision.
    // This is a storage policy; model/stage fidelity still requires validation.
    const bool is_scnet = (arch == "scnet");

    // BTC chords: a 12 MB model whose weight matrices are all 128x128 or
    // 128x256 — small enough that quantisation buys little, and the FFN convs
    // are (3, 128, 128) whose K=3 does not tile a Q4_K 32-element block any
    // better than CREPE's 64-tap kernels do. Norms/biases stay F32 as
    // everywhere else. F16 is the intended shipping format; the tool will still
    // run on it but do not expect much.
    const bool is_btc = (arch == "btc");

    // Supertonic-3 (#434): quantize ONLY the big vector-field / vocoder 2-D
    // matmul weights (vf.* / voc.*). Everything else — the CPU-side duration
    // predictor + text encoder (dp.* / te.*, tiny), the char embedders, the
    // baked style prototypes / uncond tokens, all voice.* presets and the
    // text.* index tables — stays at source precision. The dwconv kernels are
    // 3-D and already fall out via ok_dims.
    const bool is_supertonic = (arch == "supertonic-tts");
    // Tiny-Voca TTS (arch "tiny-voca"): all 2-D matmul rows are 192 or 640
    // wide, so no K-quant tiles them (Q6_K -> Q8_0, Q5_K -> Q5_0, Q4_K -> Q4_0
    // row-width fallbacks). Measured on the pinned probe (docs/validation/
    // tiny-voca-20261231.md#quantization): F32, Q8_0 (0/110 English ASR word
    // errors; acoustic cos 0.99998), Q4_0/Q4_K (acoustic cos 0.70, 5 drifted
    // durations, 1/110). Floor below: block matmuls F16 + the 8 small
    // projection/embedding matrices F32 = F32-like audio (waveform cos 0.9993
    // male / 0.9998 female, exact durations, ASR tokens equal to F32).
    const bool is_tiny_voca = (arch == "tiny-voca" || arch == "tiny_voca");

    const bool is_chatterbox =
        (arch.find("chatterbox") != std::string::npos || arch.find("kartoffelbox") != std::string::npos);
    // CosyVoice3: the three sub-models live in separate GGUFs but share the
    // `cosyvoice3-` arch prefix (llm / flow / hift). For the LLM sub-model
    // we skip the speech-token embedding + LM-head tensors — they're small
    // (6761 × 896) and quantising them adds noise to the AR sampling
    // logits (same reasoning as llama.cpp's Q4_K_M keeping `output.weight`
    // off the Q4_K path). For the flow sub-model the `input_embd.w` and
    // the `spk_affine` projection stay at full precision too. HiFT is too
    // small to bother quantising (42 MB F16) — the tool will still run on
    // it but the gains are negligible.
    const bool is_cosyvoice3 = (arch.find("cosyvoice3") != std::string::npos);
    // F5-TTS: DiT flow-matching with 32-step Euler ODE. The conditioning
    // pathway (AdaLN modulation, timestep MLP, input/output projections,
    // conv-pos embeddings) must stay at F16 — quantization noise compounds
    // through 22 layers × 32 steps × 2 (CFG) = 1408 forward passes.
    // DiT bulk weight matrices (QKV, O-proj, FFN) can be quantized. Text
    // encoder, Vocos, and the AdaLN/timestep/input/final projections are
    // kept at original precision. Previously this backend was skipped
    // entirely because read_tensor_f32 couldn't dequantize — that's fixed.
    const bool is_f5tts = (arch.find("f5-tts") != std::string::npos || arch.find("f5tts") != std::string::npos);
    // ACE-Step 1.5 Turbo DiT (arch "acestep-dit", MIT):
    // Measured per-tensor outlier scan on ACE-Step/Ace-Step1.5 (2.39B):
    //   - decoder.time_embed*.linear_2 / time_proj have 27-123.5x outliers and
    //     modulate all 24 layers via AdaLN-Zero; quantizing them drops Q8_0
    //     cosine from 0.99999 to 0.967 and uniform Q4_K to 0.805.
    //   - Keep time_embed*, condition_embedder, proj_in, proj_out at source
    //     precision (F16/F32), matching F5-TTS & ComfyUI-GGUF DiT rules.
    //   - For sub-8-bit quants (Q4_K, etc.), promote entry/exit layers
    //     (layers.0, layers.23) to Q8_0 and outlier-heavy projections
    //     (cross_attn.o_proj 69.3x, self_attn.v_proj, mlp.down_proj 48x) to Q6_K.
    // Set CRISPASR_ACESTEP_QUANT_ALL=1 to bypass for controlled A/B sweeps.
    const bool is_acestep_dit = (arch == "acestep-dit");
    const char* env_acestep_all = std::getenv("CRISPASR_ACESTEP_QUANT_ALL");
    const bool acestep_quant_all = is_acestep_dit && env_acestep_all && *env_acestep_all && *env_acestep_all != '0';
    // The granite-speech 4.1 family ("granite_speech" base + plus, "granite_nle"
    // for the non-autoregressive variant) all share the same 16-layer Conformer
    // encoder + Q-Former projector + Granite-1B LLM, so the same quantization
    // rules apply: skip enc.* / proj.* unless explicitly overridden.
    const bool is_granite_family =
        (arch.find("granite_speech") != std::string::npos) || (arch.find("granite_nle") != std::string::npos);
    // Granite5's input embeddings are sensitive even at Q8_0: the controlled
    // embedding-only F16 substitution brings pipeline logit norms back inside
    // the reference gate (hosted precision diagnostic39979238513). Scope this
    // to the new YaRN profile so existing Granite quants remain unchanged.
    const int granite_rope_type_key = gguf_find_key(ctx_in, "granite_speech.llm.rope_scaling.type");
    const bool granite_yarn = is_granite_family && granite_rope_type_key >= 0 &&
                              gguf_get_kv_type(ctx_in, granite_rope_type_key) == GGUF_TYPE_STRING &&
                              std::string(gguf_get_val_str(ctx_in, granite_rope_type_key)) == "yarn";
    // Optional: downcast granite-family encoder F32 weights to F16 instead of
    // preserving F32. Halves the encoder footprint (~960 MB on 4.1-2b) at
    // negligible quality cost — F16 is what every Whisper / Llama / parakeet
    // GGUF in the wild uses for encoder weights. Off by default to keep the
    // canonical Q4K bit-identical to F16 reference; opt in with the env var.
    const char* env_enc_f16 = std::getenv("CRISPASR_GRANITE_ENC_F16");
    const bool granite_enc_to_f16 = is_granite_family && env_enc_f16 && *env_enc_f16 && *env_enc_f16 != '0';
    // Optional: quantize EVERYTHING for the granite family — including the
    // 16-layer Conformer encoder and the Q-Former projector that we
    // normally pin at F32/F16. Produces the published `-mini` variant
    // (~1.7 GB on 4.1-2b) at the cost of ~0.93 cosine parity instead
    // of ~0.999. Off by default; opt in with the env var.
    const char* env_quant_all = std::getenv("CRISPASR_GRANITE_QUANT_ALL");
    const bool granite_quant_all = is_granite_family && env_quant_all && *env_quant_all && *env_quant_all != '0';

    // Granite5 Q4_K needs higher precision in the value/readout projections.
    // Controlled original-reference tests retain the head, attention values and
    // FFN down projections; the bulk query/key/output and FFN gate/up weights
    // remain Q4_K. Existing non-YaRN Granite models keep their original recipe.
    const char* granite_q4_legacy_env = std::getenv("CRISPASR_GRANITE_Q4_LEGACY");
    const bool granite_q4_legacy = granite_q4_legacy_env && *granite_q4_legacy_env && *granite_q4_legacy_env != '0';
    const bool granite_yarn_q4 = granite_yarn && qtype == GGML_TYPE_Q4_K && !granite_quant_all && !granite_q4_legacy;
    if (granite_yarn_q4) {
        printf("%s: Granite5 Q4_K keeps value/down projections at source precision "
               "(CRISPASR_GRANITE_Q4_LEGACY=1 restores the previous recipe)\n",
               __func__);
    }

    // OmniASR-CTC: 48-layer wav2vec2-style encoder + CTC head. Per-layer
    // activation cosine analysis on JFK (Q4_K vs Q8_0 dumps via
    // OMNIASR_DUMP_DIR) shows drift accumulates: layers 0–35 stay at
    // cos ≥ 0.995, layers 36–47 drop to ≈0.98. CTC argmax is structurally
    // sensitive to compounded drift (no internal LM smoothing), so the
    // tail-layer drop is enough to flip frames into the blank token,
    // producing single-character drops on JFK. See LEARNINGS "Q4_K is
    // too lossy as the default for CTC-decoded ASR" for the full
    // diagnosis.
    //
    // Default: keep the last 12 encoder layers (cutoff = n_enc - 12) at
    // F16; quantize earlier layers normally. Override the cutoff via env
    // (count of tail layers to keep at F16; 0 = full quant, n_enc =
    // skip whole encoder). Opt out entirely with
    // CRISPASR_OMNIASR_QUANT_ALL=1 to ship a smaller variant at the
    // documented ~22% WER cost.
    const bool is_omniasr_ctc =
        (arch.find("omniasr-ctc") != std::string::npos) || (arch.find("omniasr_ctc") != std::string::npos);
    int omniasr_n_enc = 0;
    // Default: keep first 4 encoder layers at F16. Empirically determined
    // by sweeping CRISPASR_OMNIASR_KEEP_F16_HEAD ∈ {0, 4, 8, 12, 16} on
    // JFK (Q4_K + head=N → 5% WER) vs uniform Q4_K (22.7% WER) vs Q8_0
    // (0% WER). head=4 is the smallest cutoff that prevents noise from
    // compounding through the residual stream — it adds ~107 MB to the
    // Q4_K size (551→658 MB) for ~17 percentage points of WER recovery.
    //
    // Counter-intuitive finding: tail-skip was WORSE than uniform Q4_K
    // (preserves accumulated upstream noise more faithfully through F16
    // math). Don't try to "save" the late layers; stop noise at entry.
    int omniasr_keep_head = 4;
    int omniasr_keep_tail = 0;
    if (is_omniasr_ctc) {
        int key = gguf_find_key(ctx_in, "omniasr.n_enc_layers");
        if (key >= 0)
            omniasr_n_enc = (int)gguf_get_val_u32(ctx_in, key);
        if (const char* env_h = std::getenv("CRISPASR_OMNIASR_KEEP_F16_HEAD"))
            omniasr_keep_head = std::max(0, atoi(env_h));
        if (const char* env_t = std::getenv("CRISPASR_OMNIASR_KEEP_F16_TAIL"))
            omniasr_keep_tail = std::max(0, atoi(env_t));
    }
    const char* env_omniasr_all = std::getenv("CRISPASR_OMNIASR_QUANT_ALL");
    const bool omniasr_quant_all = is_omniasr_ctc && env_omniasr_all && *env_omniasr_all && *env_omniasr_all != '0';
    // Layers in [0, head_cutoff) stay F16; layers in [tail_cutoff, n_enc) stay F16.
    const int omniasr_head_cutoff = is_omniasr_ctc && !omniasr_quant_all ? omniasr_keep_head : 0;
    const int omniasr_tail_cutoff =
        is_omniasr_ctc && !omniasr_quant_all ? std::max(0, omniasr_n_enc - omniasr_keep_tail) : omniasr_n_enc;
    if (is_omniasr_ctc && !omniasr_quant_all && (omniasr_keep_head + omniasr_keep_tail) > 0) {
        if (omniasr_keep_head > 0 && omniasr_keep_tail == 0) {
            printf("%s: omniasr-ctc — keeping enc.0-%d (head) at F16 to "
                   "prevent CTC drift (CRISPASR_OMNIASR_QUANT_ALL=1 to override)\n",
                   __func__, omniasr_head_cutoff - 1);
        } else {
            printf("%s: omniasr-ctc — keeping enc.0-%d (head) + enc.%d-%d (tail) at F16\n", __func__,
                   omniasr_head_cutoff - 1, omniasr_tail_cutoff, omniasr_n_enc - 1);
        }
    }

    // Qwen3-TTS: the talker block weights (attn, ffn) are safe to quantize,
    // but several tensor groups are read via ggml_backend_tensor_get /
    // lookup_rows and are precision-sensitive:
    //   - speaker.* — ECAPA speaker encoder (small 1D/3D convs)
    //   - code_pred.token_embd.* — codec embedding lookups
    //   - code_pred.output.* — per-codebook lm_head (small, sampling-critical)
    //   - talker.token_embd.* — text/audio token embedding lookup
    //   - talker.text_proj.* — text projection (small)
    //   - talker.codec_bridge.* — codec bridge projection (small)
    //   - code_pred.small_to_mtp.* — 1.7B dimension projection (small)
    // The bulk weights (talker.blk.*.attn_*, talker.blk.*.ffn_*,
    // code_pred.blk.*) are safe to quantize.
    const bool is_qwen3_tts = (arch.find("qwen3tts") != std::string::npos);

    // MOSS-TTS-v1.5 (arch "moss-tts"): quantize the Qwen3-8B backbone bulk
    // (llm.blk.*.attn_*, llm.blk.*.ffn_*) but keep the precision-sensitive
    // lookups/heads at F16 — the token embedding (llm.embed), the text lm_head
    // (llm.lm_head), and the 32 audio embedding tables + 32 audio LM heads
    // (moss.audio_embed.*, moss.audio_head.*) that map codebook indices to/from
    // hidden space and drive per-codebook sampling. (The transformer codec ships
    // as a separate F16 GGUF and is never quantized here.)
    const bool is_moss_tts = (arch.find("moss-tts") != std::string::npos || arch.find("moss_tts") != std::string::npos);
    const bool is_moss_tts_local = (arch == "moss-tts-local" || arch == "moss_tts_local");
    const bool moss_local_quant_all = (getenv("CRISPASR_MOSS_LOCAL_QUANT_ALL") != nullptr);

    // OmniVoice: Qwen3 backbone + audio_embeddings + audio_heads.
    // Keep audio_embd (8200×1024) and audio_output (8200×1024) at original
    // precision — they map codebook indices to/from hidden space, and
    // quantization noise in the output head corrupts the masked iterative
    // decode. LLM backbone weights (llm.blk.*) are safe to quantize.
    const bool is_omnivoice = (arch.find("omnivoice") != std::string::npos);

    // Parler TTS: DAC audio codec weights are precision-sensitive. Audio
    // codecs reconstruct waveforms from codebook embeddings and small
    // conv stacks — quantization noise in the decoder produces audible
    // artefacts (same reasoning as chatterbox vocoder skip). Keep all
    // dac.* tensors at original precision. The MusicGen decoder needs 8 bits:
    // in Q4_K it spoke no word and never ended, with 5 or 6 bits in its blocks
    // it slurred some. The T5 encoder of the description takes 4.
    const bool is_parler = (arch.find("parler") != std::string::npos);

    // Dia TTS: 1.6B Llama-style encoder + AR decoder with DAC codec.
    // Dia uses scale=1.0 attention (no 1/sqrt(d)) making it sensitive
    // to quantization noise — similar to the OmniASR CTC drift issue.
    // Quantize Q/K/V/O projections + MLP (gate/up/wo) + decoder heads.
    // Keep embeddings, norms, and DAC codec at original precision.
    const bool is_dia = (arch.find("dia") != std::string::npos);

    // VibeVoice TTS (arch "vibevoice-tts"): two Qwen2 backbones (lm.*, tts_lm.*)
    // drive a diffusion prediction head (pred.*) that emits acoustic latents,
    // which an acoustic connector (at_conn.*, semantic se_conn.*) feeds back
    // into the LM, an EOS classifier (tts_eos.*) stops, and a VAE decoder
    // (at_dec.*, st_dec.*) renders to waveform. The prediction head runs under
    // Classifier-Free Guidance (cfg_scale=3.0 for the Realtime model) over 20
    // DPM-Solver++ steps, so a small q8_0/q4 error in pred.* is amplified ~3×
    // per step and compounds across steps and across the AR feedback loop —
    // enough to push the first few frames onto a wrong diffusion trajectory
    // that decodes as a hallucinated non-speech "music" onset before the voice
    // (issue #171, seen on q8_0). The default (no carve-out) quantizes 22/26
    // pred.* tensors plus at_conn/tts_eos. Keep that trajectory/control stack —
    // pred.*, at_conn.*, se_conn.*, tts_eos.*, tts_types.* — at source precision
    // (all small: q8_0 grows ~40 MB, q4_k ~75 MB). The VAE decoder (at_dec.*,
    // st_dec.*) is deliberately NOT protected: it is a large deterministic
    // renderer, it commonly runs on CPU (VIBEVOICE_VAE_BACKEND), and protecting
    // it would nearly double the q4_k size without touching the music-onset
    // cause. Only its small later stages have a floor of Q8_0 (see
    // vibevoice_q8_floor). Force full quant with CRISPASR_VIBEVOICE_QUANT_ALL=1.
    const bool is_vibevoice = (arch.find("vibevoice") != std::string::npos);
    const char* env_vv_all = std::getenv("CRISPASR_VIBEVOICE_QUANT_ALL");
    const bool vibevoice_quant_all = is_vibevoice && env_vv_all && *env_vv_all && *env_vv_all != '0';
    const ggml_tensor* vibevoice_lm_ffn =
        is_vibevoice ? ggml_get_tensor(ctx_in_ggml, "lm.layers.0.ffn.up.weight") : nullptr;
    const bool vibevoice_narrow_lm = vibevoice_lm_ffn && vibevoice_lm_ffn->ne[0] % ggml_blck_size(GGML_TYPE_Q4_K) != 0;
    bool vibevoice_asr_streaming = false;
    if (const int key = gguf_find_key(ctx_in, "vibevoice.asr_streaming"); key >= 0)
        vibevoice_asr_streaming = gguf_get_val_u32(ctx_in, key) != 0;
    const char* env_vv_frontend = std::getenv("CRISPASR_VIBEVOICE_ASR_FRONTEND_F16");
    const bool vibevoice_asr_frontend_f16 =
        vibevoice_asr_streaming && env_vv_frontend && *env_vv_frontend && *env_vv_frontend != '0';

    // Breeze TTS 2 (#412): T5Gemma2 text encoder -> Qwen3 backbone -> 12L depth
    // decoder over 16 codebooks. Four families stay at source precision, all of
    // them small and all of them decision-making rather than bulk compute:
    //   backbone.audio_embd.weight  the TIED summed-codebook embedding. One
    //       physical tensor is bound to BOTH the backbone's audio input embed
    //       and the depth decoder's token embed (config.tie_codebooks_embeddings,
    //       breeze.py:1102-1108), so quantization error here is paid twice per
    //       codebook per frame, on a pure lookup that has no matmul to average
    //       it out. 134 MB at F16.
    //   backbone.codebook0_head.weight  2052 rows, where row 2051 IS the
    //       backbone EOS class (breeze.py:922-923). An EOS logit nudged by
    //       quantization noise changes the UTTERANCE LENGTH, which is the
    //       zonos failure mode above, one file down. 8 MB.
    //   depth.cb_head.{0..14}.weight  the 15 per-codebook output heads. Their
    //       argmax IS the emitted code; there is no downstream layer to absorb
    //       a wrong pick, and a head-15 error is inaudible as "a bug" and
    //       audible as codec grit. 63 MB for all fifteen.
    //   te_proj.weight / depth.projection.weight  the two single-tensor bridges
    //       between components (1152->2048 text encoder -> backbone; 2048->1024
    //       backbone hidden -> depth frame 0). Every text token and every frame
    //       passes through one of them. 9 MB together.
    // Total carve-out ~214 MB, against a ~2.85 B live-parameter model.
    //
    // te.token_embd.weight (262158 x 1152, 302 M params / 604 MB at F16) is the
    // one genuinely expensive call. It is kept at source precision BY DEFAULT,
    // following every other TTS backend here (bark token_embd, chatterbox
    // t3.text_emb, zonos embeddings, dia embedding): in TTS a text-embedding row
    // is a pronunciation, and a mangled row is a mispronounced word rather than
    // a slightly worse average. Set CRISPASR_BREEZE_QUANT_TEXT_EMBD=1 to include
    // it and save ~450 MB, which is the difference between a ~2.2 GB and a
    // ~1.75 GB q4_k. That is a real trade and it should be measured, not assumed
    // — hence a switch rather than a silent choice in either direction.
    //
    // ⚠ SHAPE NOTE, not a rule: the text encoder is d=1152 and 1152 % 256 == 128,
    // so NO tensor whose ne0 is 1152 (te.token_embd, te.blk.*.attn_{q,k,v},
    // te.blk.*.ffn_{gate,up}) can be a k-quant — those fall back to a legacy
    // quant even when --q4_k is asked for. te.blk.*.attn_output (ne0 1024) and
    // te.blk.*.ffn_down (ne0 6912) k-quantize normally. Expect a mixed text
    // encoder and do not read the fallback as a bug.
    const bool is_breeze = (arch == "breeze-tts-2");
    const char* env_bz_te = std::getenv("CRISPASR_BREEZE_QUANT_TEXT_EMBD");
    const bool breeze_quant_text_embd = is_breeze && env_bz_te && *env_bz_te && *env_bz_te != '0';

    // Zonos TTS: 26-layer GQA transformer + 9-codebook DAC heads.
    // Uniformly quantizing all tensors inflates the EOS logit at prefill
    // by ~0.9 units (−1.125 → −0.21 in Q4_K), pushing P(EOS) from ~38 %
    // to ~60 %+ and causing every seed to emit EOS at step 0. The error
    // accumulates from two sources: backbone hidden-state drift AND
    // per-codebook head weight noise. Keeping the output heads + input
    // embeddings + prefix-conditioner at F16 adds only ~82 MB overhead
    // (36 + 36 + 10) but eliminates the EOS boundary instability.
    // Only the 210 backbone projection tensors are quantized.
    const bool is_zonos = (arch.find("zonos") != std::string::npos);

    // LFM2-Audio: hybrid conv+attention backbone. The text/audio embedding
    // (lfm.embed_tokens — also serves as LM head via tied weights), the
    // audio adapter MLP, and the Mimi codec are all precision-sensitive.
    // The FastConformer encoder's FFN and attention projection weights can
    // be quantized; the depthwise conv weights are too small. Only the
    // LFM backbone layers (lfm.layers.*) and depthformer layers
    // (depth.layers.*) have bulk weights safe for Q4_K. Keep:
    //   - lfm.embed_tokens (sampling-critical, like llama output.weight)
    //   - audio_embd.* (codebook embedding lookups)
    //   - adapter.* (small, precision-sensitive)
    //   - mimi.* (audio codec — small convs, codebook lookups)
    //   - encoder.* (FastConformer — conformer drift issue, same as
    //     canary/omniasr CTC)
    //   - depth.codebook.* (codebook embedding lookups for TTS)
    //   - preprocessor.* (mel filterbank)
    const bool is_lfm2_audio = (arch.find("lfm2-audio") != std::string::npos);

    // LFM3-Audio (#743, arch "lfm3audio"; policy in docs/lfm3-audio/PLAN.md).
    // Quantize only the big mat-mul weights. Kept at source precision:
    //   - every norm and bias (generic rules), the short-conv kernels
    //     (*.conv.kernel, [H, 3|7]), the whole conv downsampler enc.ds.*
    //     (incl. lin_out — it consumes un-normalised mel-derived features),
    //     the front end mel.*, and the audio->LLM projector proj.* (4.7 M
    //     params at the modality boundary; also excluded generically)
    //   - attn.gate ([2048 -> 16], one scalar per head into a sigmoid)
    //   - tts.depth.mask_embd (one learned vector)
    // Floors (applied below, only when a lower quant was chosen):
    //   - llm.tok_embd.weight is ALSO the tied lm_head (128000 x 2048): never
    //     below Q6_K -> Q6_K in Q4_K/Q5_K/legacy mixes, Q8_0 stays Q8_0
    //   - enc.blk.* matmuls (~100 M params, run once per utterance): Q8_0
    const bool is_lfm3_audio = (arch == "lfm3audio");

    // Pokka TTS (bgub/pokka, arch "pokka"; policy in docs/pokka/PLAN.md). Quantize the backbone and flow-head
    // mat-muls (flow_lm.transformer.*, flow_lm.flow_net.{cond_embed,res_blocks,final_layer.adaLN}) and the
    // Vocos 2-D weights. Kept at source precision: the whole Mimi encoder (mimi.*, run once per cloned voice),
    // voice presets (voice.*), frontend blobs (frontend.*, I8), the token embedding (upstream ships it F16),
    // the latent-space projections at the model boundaries (input_linear, speaker_proj, flow input_proj and
    // final_layer.linear: they map to/from the 32-dim latent whose scale the vocoder sees), the EOS head
    // (out_eos: a raw logit thresholded at -4), and the time-embedding MLPs (only used for t_const).
    // Floor: vocos.* at Q8_0 (upstream ships its vocoder Q8; ConvNeXt+iSTFT phase output is noise-sensitive).
    const bool is_pokka = (arch == "pokka");

    // Mini-Omni2: Whisper-small encoder + whisperMLP adapter + Qwen2-0.5B LLM.
    // Only the LLM layers (llm.blk.*) should be quantized. Keep:
    //   - audio.* (Whisper encoder — conformer drift, same issue as canary)
    //   - adapter.* (small SwiGLU adapter, precision-sensitive)
    //   - llm.token_embd.weight (tied with lm_head, sampling-critical)
    //   - llm.output_norm.weight (small, F32 anyway)
    const bool is_mini_omni2 = (arch.find("mini-omni2") != std::string::npos);

    // MioTTS: Qwen3 LLM + MioCodec vocoder. The codec (wave_prenet,
    // wave_decoder, wave_prior/post_net, wave_upsampler, istft_head) is
    // precision-sensitive — SnakeBeta's sin²(exp(α)*x) amplifies F16
    // rounding through the UpSampler ConvTranspose chain. Keep all
    // codec.* weights at original precision; only the LLM layers (blk.*)
    // and output/embedding can be quantized.
    const bool is_miotts = (arch.find("miotts") != std::string::npos);

    // ArkTTS (Audio8-TTS-Realistic-0.6b): 24-layer slow transformer + 4-layer
    // fast subnetwork + BigVGAN/Snake vocoder. The codec (codec.*) is
    // precision-sensitive: Snake activations amplify quantization noise through
    // the ConvTranspose upsampling chain. The token embedding (embeddings.weight)
    // is tied with the LM head (155776 x 896) and drives autoregressive next-token
    // logits; quantizing it degrades logit margins. The codebook embeddings
    // (codebook_embeddings, fast_embeddings, fast_output) are small codebook
    // lookup tables. Keep codec.*, embeddings.weight, codebook_embeddings.*,
    // and fast_embeddings/output at source precision; the 24 slow transformer
    // layers and 4 fast transformer layers are safe to quantize.
    const bool is_arktts = (arch == "arktts" || arch == "audio8-tts" || arch == "ark-tts");

    // Canary-Qwen: FastConformer encoder + linear projection + Qwen3-1.7B LLM.
    // The encoder is precision-sensitive (conformer drift), keep at source.
    // Only LLM block projections (blk.*.attn_*, blk.*.ffn_*) should be quantized.
    // Keep: encoder.*, preprocessor.*, proj.*, token_embd.*, output_norm.*
    const bool is_canary_qwen =
        (arch.find("canary_qwen") != std::string::npos || arch.find("canary-qwen") != std::string::npos);

    // Qwen3-ASR: Whisper-style 18-layer full-attention audio tower + Qwen3
    // LLM. Sub-8-bit audio.* compounds per-block drift (#218 diff harness:
    // blk00 cos_mean 0.9996 → blk17 0.973 on a 145 s clip) until greedy
    // decode flips to "language none" / empty output on long audio. Floor
    // the tower at Q8_0 (~lossless, cos ≥ 0.9999/blk) instead of keeping it
    // F16 outright — same drift class as the canary/mini-omni2 encoder
    // carve-outs at ~half their size cost. CRISPASR_QWEN3ASR_QUANT_AUDIO=1
    // quantizes audio.* at the target type anyway (A/B gate).
    // dots_scribe is a Qwen3-ASR-1.7B fine-tune with the same tensors.
    const bool is_qwen3_asr = (arch == "qwen3asr" || arch == "qwen3-asr" || arch == "dots_scribe");
    const bool qwen3asr_quant_audio = []() {
        const char* e = std::getenv("CRISPASR_QWEN3ASR_QUANT_AUDIO");
        return e && *e && *e != '0';
    }();
    // Qwen3-ASR sub-6-bit recipe (#445): with plain Q4_K across the LLM, R2T2's
    // first-step logits reach only cos 0.80 vs qwen_asr and, once the model picks
    // the language itself, 9-14 of 41 FLEURS/JFK clips decode to EMPTY text.
    // Keeping blk.*.attn_v + blk.*.ffn_down at Q6_K (llama.cpp's Q4_K_M idea) and
    // the encoder front (audio.conv_out, proj1, proj2) at F16 costs +116 MB on
    // the 1.7B and gave 0 empties with near-F16 error rates in 10 languages
    // (CI 47351067730). CRISPASR_QWEN3ASR_PLAIN_Q4=1 restores the old recipe.
    const bool qwen3asr_plain_q4 = []() {
        const char* e = std::getenv("CRISPASR_QWEN3ASR_PLAIN_Q4");
        return e && *e && *e != '0';
    }();

    // Hikari (sbintuitions/hikari-medium): 24-layer causal encoder + 24-layer decoder.
    // Sub-8-bit enc.* compounds per-block drift across the 24 causal self-attention
    // layers (encoder cos drops to 0.36; breaks delicate WAIT token logit margins
    // and causes German translation repetition/hallucinations). Floor enc.* at
    // Q8_0 (~lossless) when targeting sub-8-bit quants (e.g. Q4_K).
    // CRISPASR_HIKARI_QUANT_ENCODER=1 quantizes enc.* at the target type anyway (A/B gate).
    const bool is_hikari = (arch == "hikari");
    const bool hikari_quant_encoder = []() {
        const char* e = std::getenv("CRISPASR_HIKARI_QUANT_ENCODER");
        return e && *e && *e != '0';
    }();

    // Bark TTS: 3 GPT-2 sub-models + EnCodec decoder.
    // Embeddings (token_embd, pos_embd), output heads, and the entire
    // EnCodec decoder are read via CPU tensor_get_row_f32 / tensor_get_all_f32
    // and are precision-sensitive. Only attn/ffn projection weights
    // (attn_qkv, attn_output, ffn_up, ffn_down) should be quantized.
    // Verified: Q4_K of all tensors produces near-zero audio (peak 0.001);
    // Q8_0 works fine; selective Q4_K (projections only) is safe.
    const bool is_bark = (arch.find("bark") != std::string::npos);

    // Orpheus TTS: Llama-3.2-3B with SNAC 24 kHz codec. The token embedding
    // is tied with the LM head (no separate output.weight). The talker emits
    // peaked SNAC codec distributions — quantizing the embedding/head breaks
    // the super-frame slot pattern and produces gibberish. Keep
    // talker.token_embd.weight at F16; block projections are safe to quantize.
    const bool is_orpheus = (arch.find("orpheus") != std::string::npos);

    // TADA TTS: Llama-3.2-3B talker + per-token flow-matching head. The
    // conditioning path and FM head are unusually precision-sensitive:
    // small errors in acoustic/time embeddings and FM velocity predictions
    // compound over Euler steps and CFG, changing predicted durations and
    // codec-frame placement. Keep token embeddings, all TADA conditioning,
    // and the FM head at source precision; quantize only the large talker
    // block projection matrices.
    const bool is_tada = (arch.find("tada-tts") != std::string::npos || arch.find("tada_tts") != std::string::npos);
    const char* env_tada_all = std::getenv("CRISPASR_TADA_QUANT_ALL");
    const bool tada_quant_all = is_tada && env_tada_all && *env_tada_all && *env_tada_all != '0';
    if (is_tada && tada_quant_all) {
        printf("%s: tada-tts - quantizing precision-sensitive tada.* tensors (experimental override)\n", __func__);
    }
    int tada_n_layers = 0;
    int tada_keep_head = 0;
    int tada_keep_tail = 0;
    if (is_tada) {
        int key = gguf_find_key(ctx_in, "tada.talker.n_layers");
        if (key >= 0)
            tada_n_layers = (int)gguf_get_val_u32(ctx_in, key);
        if (const char* env_h = std::getenv("CRISPASR_TADA_KEEP_F16_HEAD"))
            tada_keep_head = std::max(0, atoi(env_h));
        if (const char* env_t = std::getenv("CRISPASR_TADA_KEEP_F16_TAIL"))
            tada_keep_tail = std::max(0, atoi(env_t));
        if (tada_quant_all) {
            tada_keep_head = 0;
            tada_keep_tail = 0;
        }
        if (!tada_quant_all && (tada_keep_head > 0 || tada_keep_tail > 0)) {
            const int tail_start = std::max(0, tada_n_layers - tada_keep_tail);
            if (tada_keep_head > 0 && tada_keep_tail > 0) {
                printf("%s: tada-tts - keeping talker.blk.0-%d (head) + talker.blk.%d-%d (tail) at source precision "
                       "(override with CRISPASR_TADA_KEEP_F16_HEAD/TAIL, full quant with CRISPASR_TADA_QUANT_ALL=1)\n",
                       __func__, tada_keep_head - 1, tail_start, tada_n_layers - 1);
            } else if (tada_keep_head > 0) {
                printf("%s: tada-tts - keeping talker.blk.0-%d (head) at source precision "
                       "(override with CRISPASR_TADA_KEEP_F16_HEAD/TAIL, full quant with CRISPASR_TADA_QUANT_ALL=1)\n",
                       __func__, tada_keep_head - 1);
            } else {
                printf("%s: tada-tts - keeping talker.blk.%d-%d (tail) at source precision "
                       "(override with CRISPASR_TADA_KEEP_F16_HEAD/TAIL, full quant with CRISPASR_TADA_QUANT_ALL=1)\n",
                       __func__, tail_start, tada_n_layers - 1);
            }
        }
    }

    // dots.tts: Qwen2.5-1.5B LLM + 18L DiT flow-matching + 24L PatchEncoder.
    // The ENTIRE DiT (velocity field predictor) must stay at source precision:
    // it runs in a CFG flow-matching loop (16 Euler ODE steps × 18 layers × 2
    // CFG = 576 forwards) where per-step q8 noise compounds and DERAILS
    // generation (validated: q8 DiT blocks → flow-match cos 0.994 → no-EOS
    // runaway / garbled audio). So keep ALL dots.dit.* at F16, not just the
    // conditioning pathway — the attn/ffn block weights matter too. The LLM
    // (cos 0.999 on q8, dots-tts-llm diff) and PatchEncoder (cos 0.9999 on q8)
    // blocks quantize safely, so q8 LLM + q8 penc + F16 DiT gives a ~2 GB core
    // with an accurate flow-match (mixed-quant footprint default). Keep at
    // source precision:
    //   - dots.dit.* — the whole flow-matching head (blocks + AdaLN + in/final/time)
    //   - hidden_proj.* — LLM→DiT condition projection
    //   - latent_proj.* — latent→DiT input
    //   - coordinate_proj.* — noise coordinate projection
    //   - xvec_proj.* — speaker embedding projection
    //   - eos_proj.* — EOS detection head
    //   - llm.tok_emb.* — token embedding (sampling-critical)
    //   - latent_stats.* — denormalization constants
    //   - penc.in_proj/out_proj/ds_conv — PatchEncoder I/O
    // Vocoder and speaker encoder are in separate GGUFs — quantize normally.
    const bool is_dots_tts = (arch.find("dots-tts") != std::string::npos || arch.find("dots_tts") != std::string::npos);
    // FireRedTTS3 (#377): mirror the dots.tts lesson — a flow-matching head
    // audibly degrades under weight quantization, so keep the WHOLE DiT and
    // the PatchEncoder at F16; quantize only the Qwen3-1.7B backbone matmuls.
    // The redae companion (arch fireredtts3-redae) is an autoencoder over
    // 24 kHz audio — also quality-critical: quantize nothing but the Qwen3
    // stack projections there, keep in/out/istft I/O at F16.
    const bool is_fireredtts3 = (arch.find("fireredtts3") != std::string::npos);
    // ARK-ASR-3B: keep the tied embedding/lm_head (dec.embed.weight) and the
    // whole Whisper encoder + adapter (mel-sensitive, small vs the 36L decoder)
    // at F16; quantize only the decoder attn/ffn projections.
    const bool is_arkasr = (arch.find("arkasr") != std::string::npos);

    // Whisper-VAD-EncDec (#305): keep the positional embedding at F16 — see the
    // exclusion in should_quantize below.
    const bool is_whisper_vad =
        (arch.find("whisper_vad") != std::string::npos || arch.find("whisper-vad") != std::string::npos);

    // higgs-audio-v3-stt: Whisper encoder + Qwen3-1.7B decoder with TIED
    // input/output embeddings (token_embd.weight == output.weight). Both the
    // embedding lookup and the lm_head share these rows, so quantization noise
    // there directly perturbs every logit — keep them at source precision (the
    // attention/FFN blocks quantize normally). The learned audio.embed_positions
    // has no "weight" suffix so it is already skipped by the is_weight test, and
    // the conv stacks are 3-D (skipped by ok_dims).
    const bool is_higgs = (arch == "higgs-stt");

    // Parakeet RNNT: the transducer joint network (joint.{enc,pred,out}.weight)
    // and decoder embedding are structurally sensitive to quantization noise.
    // The joint network's blank/non-blank decision is a ~3001-way argmax where
    // the blank token competes with every real token — quantization noise can
    // flip frames from blank to non-blank, causing the RNNT greedy decoder to
    // enter a non-terminating emission loop. TDT models are less affected
    // because the duration head provides an independent advance mechanism.
    // Default: keep joint.* and decoder.embed.* at source precision for RNNT
    // models (n_tdt_durations==0). Override with CRISPASR_PARAKEET_QUANT_ALL=1.
    // GigaAM-v3: the RNN-T head is the same blank-vs-token argmax as parakeet's
    // (a 1025-way decision where a flipped blank sends the greedy decoder into a
    // non-terminating emission loop), and both heads are tiny — joint.* +
    // decoder.embed.* together are under 2 MB against a 220 M-param encoder, so
    // keeping them at source precision costs nothing. The CTC head (head.ctc.*)
    // is the same argument, one matmul wide. The Multilingual-v2 language
    // tensors (lang.*: embedding table, FiLM projections, late fusion) are
    // F32 in the converter's output as well and stay so. Override with
    // CRISPASR_GIGAAM_QUANT_ALL=1.
    const bool is_gigaam = (arch == "gigaam");
    const char* env_gigaam_all = std::getenv("CRISPASR_GIGAAM_QUANT_ALL");
    const bool gigaam_quant_all = is_gigaam && env_gigaam_all && *env_gigaam_all && *env_gigaam_all != '0';
    if (is_gigaam && !gigaam_quant_all) {
        printf("%s: gigaam — keeping joint.*, decoder.*, head.ctc.*, encoder.pre.* and lang.* at source "
               "precision (override with CRISPASR_GIGAAM_QUANT_ALL=1)\n",
               __func__);
    }

    // t5 / MADLAD-400 (#333). Keeping `shared.embed.weight` and
    // `lm_head.weight` at source precision is OPT-IN, because it was measured
    // and it LOSES.
    //
    // The reasoning that motivated it was: those two carry the whole 256K
    // vocabulary, Q4_K's worst stages were enc_embed 0.9974 and enc_out 0.9937,
    // therefore the loss is embedding-driven. Wrong. Re-quantizing with them
    // held wide and diffing against the reference archive:
    //
    //     q8_0   3.38 -> 3.62 GB   worst cos 0.999922 -> 0.999920
    //     q4_k   2.04 -> 2.41 GB   worst cos 0.992929 -> 0.992606
    //
    // Bigger and no better. The new worst stages say why — cross_v_blk0,
    // enc_out, cross_k_blk0 — i.e. the error is what ACCUMULATES through 32
    // encoder blocks, not what the embedding lookup rounds off. A wide
    // embedding cannot fix a stack that has already drifted.
    //
    // Kept and inverted rather than deleted: a different T5 checkpoint (tied
    // embeddings, a smaller vocabulary, an imatrix run) could land differently,
    // and the lever costs nothing switched off.
    const bool is_t5 = (arch == "t5");
    const char* env_t5_keep = std::getenv("CRISPASR_T5_KEEP_EMBED");
    const bool t5_keep_embed = is_t5 && env_t5_keep && *env_t5_keep && *env_t5_keep != '0';
    if (t5_keep_embed) {
        printf("%s: t5 — keeping shared.embed.* and lm_head.* at source precision "
               "(CRISPASR_T5_KEEP_EMBED=1; measured BIGGER and no better on madlad400 — "
               "see the note in this file)\n",
               __func__);
    }

    // Marian / Opus-MT: everything is quantized by default, and that is a
    // measured choice. `shared.embed.weight` is the input embedding of the
    // encoder AND the decoder AND the output projection (tied), scaled by
    // sqrt(d_model) on the way in — the obvious suspect when a quant's greedy
    // output stops matching f16. Holding it at source precision
    // (CRISPASR_MARIAN_KEEP=embed) and counting sentences whose greedy output
    // equals the reference implementation (opus-mt-de-en /14, en-de /8):
    //
    //             all quantized            embedding kept
    //     q8_0    84 MB   12/14   8/8      111 MB   12/14   8/8
    //     q6_k    66 MB   11/14   7/8      101 MB   12/14   8/8
    //     q5_k    56 MB   10/14   5/8       95 MB    9/14   6/8
    //     q4_k    47 MB    8/14   3/8       89 MB   10/14   4/8
    //
    // Nearly double the file for one or two sentences, and nothing at q8_0:
    // the flips come from the 12 blocks, not the embedding (same finding as
    // t5 above). And the "mismatches" are not damage — "departs" / "leaves",
    // "reduce taxes" / "lower taxes", "on 3 October in Berlin" / "in Berlin on
    // 3 October". Translation has near-tied continuations where recognition
    // does not, so exact-match against f16 is the wrong bar for this family.
    // CRISPASR_MARIAN_KEEP stays as the lever: "embed", or a comma list of
    // name fragments to hold at source precision.
    const bool is_marian = (arch == "marian");
    std::vector<std::string> marian_keep;
    if (is_marian) {
        const char* e = std::getenv("CRISPASR_MARIAN_KEEP");
        std::string spec = e && *e ? e : "none";
        if (spec == "embed")
            spec = "shared.embed";
        if (spec != "none") {
            size_t b = 0;
            while (b <= spec.size()) {
                const size_t c = spec.find(',', b);
                const std::string item = spec.substr(b, c == std::string::npos ? std::string::npos : c - b);
                if (!item.empty())
                    marian_keep.push_back(item);
                if (c == std::string::npos)
                    break;
                b = c + 1;
            }
        }
        printf("%s: marian — keeping at source precision:", __func__);
        for (const auto& k : marian_keep)
            printf(" %s*", k.c_str());
        printf("%s\n", marian_keep.empty() ? " (nothing)" : "");
    }

    const bool is_parakeet = (arch == "parakeet");
    bool parakeet_is_rnnt = false;
    if (is_parakeet) {
        int key = gguf_find_key(ctx_in, "parakeet.n_tdt_durations");
        if (key >= 0)
            parakeet_is_rnnt = (gguf_get_val_u32(ctx_in, key) == 0);
    }
    const char* env_parakeet_all = std::getenv("CRISPASR_PARAKEET_QUANT_ALL");
    const bool parakeet_quant_all = is_parakeet && env_parakeet_all && *env_parakeet_all && *env_parakeet_all != '0';
    if (is_parakeet && parakeet_is_rnnt && !parakeet_quant_all) {
        printf("%s: parakeet RNNT — keeping joint.* and decoder.embed.* at source precision "
               "(override with CRISPASR_PARAKEET_QUANT_ALL=1)\n",
               __func__);
    }

    // TDT joint and embedding, and the head of the FastConformer CTC models: 8 bits at least. In 4 bits the blank loses
    // to letters. Wrong characters in 12 recordings of FLEURS, Q4_K before -> with this floor (Q8_0):
    //     parakeet-tdt-0.6b-ja    133.6 -> 6.2 % (5.9)    +2.5 MB, endless repetitions before
    //     stt-uz-fastconformer     35.5 -> 9.8 % (7.6)    +0.3 MB, "...chonovchon" after every word before
    //     parakeet-ctc-1.1b-ja     30.5 -> 22.4 % (20.2)  +2.1 MB
    // 15 other FastConformer models and parakeet-tdt-0.6b-v3 are as good either way.
    const bool ctc_or_tdt_floor = arch == "canary-ctc" || (is_parakeet && !parakeet_is_rnnt && !parakeet_quant_all);

    // Gemma 4 with audio: the layers and the audio encoder need 4 bits, the two embedding tables (half of the Q4_K file)
    // do with 2. Q2_K of everything recognized nothing. E2B, wrong characters in 6 recordings of FLEURS, English and
    // German: Q4_K 2.79 GB 3.7 and 1.6 %, Q2_K with this floor 2.14 GB 4.7 and 2.3 %.
    const bool is_gemma4 = arch.rfind("gemma4", 0) == 0;

    // Nemotron streaming RNN-T (arch "nemotron", #613): same joint argmax as
    // parakeet, but over a 13088-token multilingual vocab, plus the language
    // prompt projection (prompt_kernel.*). Quantizing them leaked rare-script
    // tokens (Thai U+0E48 runs) into Mandarin output. All are tiny next to the
    // encoder. Override with CRISPASR_NEMOTRON_QUANT_ALL=1.
    const bool is_nemotron = (arch == "nemotron");
    const char* env_nemotron_all = std::getenv("CRISPASR_NEMOTRON_QUANT_ALL");
    const bool nemotron_quant_all = env_nemotron_all && *env_nemotron_all && *env_nemotron_all != '0';
    if (is_nemotron && !nemotron_quant_all) {
        printf("%s: nemotron — keeping joint.*, decoder.embed.* and prompt_kernel.* at source precision "
               "(override with CRISPASR_NEMOTRON_QUANT_ALL=1)\n",
               __func__);
    }

    // Sidon speech restoration (arch "sidon"): w2v-BERT predictor + continuous
    // DAC. The 64 attention/FFN matrices (1024x1024, 1024x4096) are the bulk and
    // quantize normally; the DAC decoder is 3-D conv and is skipped by ok_dims.
    // Two 2-D tensors slip through the generic rule and should not:
    //
    //   * `...self_attn.distance_embedding.weight` (64 x 73) is the relative-
    //     position LOOKUP TABLE — one row per distance bucket, the same class as
    //     every other embedding this file already protects (tok_emb, lang_emb,
    //     whisper-vad encoder.embed_positions, voxtral codec.semantic_cb). Its
    //     73 rows bias EVERY attention score in all 8 layers, so rounding them
    //     perturbs the whole attention map rather than one projection.
    //   * `predictor.feature_projection.projection.weight` (160 x 1024) is the
    //     single 160-d feature -> 1024-d hidden input projection. Everything the
    //     predictor computes is downstream of it.
    //
    // Neither row is 256-aligned (73-bucket table rows are 64 wide; the
    // projection rows are 160), so under `--q4_k` BOTH silently take the row-fit
    // fallback to legacy Q4_0 — the crudest 4-bit type, not a k-quant — which is
    // the worst place in this model to spend precision. Keeping both at source
    // precision costs ~235 KB on a 251 MB q4_k file (0.09 %).
    //
    // MT-Sidon (arch "mtsidon", #675) shares the encoder and the decoder. Its
    // latent output head (readout.head.2, 1280 x 32) also stays: 32 values per
    // frame are everything the decoder sees, and the tensor is 80 KB.
    const bool is_sidon = (arch == "sidon" || arch == "mtsidon");
    if (is_sidon) {
        printf("%s: sidon — keeping the relative-position distance_embedding and the feature "
               "projection at source precision (they are not 256-aligned and would fall back to Q4_0)\n",
               __func__);
    }

    // First pass: determine which tensors will be quantized and compute
    // their target types. We need this BEFORE adding tensors to ctx_out
    // so that gguf_add_tensor computes correct offsets for the quantized
    // sizes.
    const int n_tensors = gguf_get_n_tensors(ctx_in);
    std::vector<ggml_type> target_types(n_tensors);
    // Effective quantization row length per tensor — t->ne[0] except for the
    // FastConformer 3D conv pointwise carve-out below, which quantizes as 2D.
    std::vector<int64_t> row_lens(n_tensors, 0);
    // Per-rule --tensor-type match counters (summarised after the first pass).
    std::vector<int> override_hits(g_type_overrides.size(), 0);
    std::vector<int> override_skips(g_type_overrides.size(), 0);

    // Report structural substitutions separately from intentional architecture rules.
    std::map<ggml_type, std::pair<int, int64_t>> row_fallbacks;
    std::map<std::pair<ggml_type, ggml_type>, std::pair<int, int64_t>> override_fallbacks;
    int skipped_expert_banks = 0;
    int64_t skipped_expert_elements = 0;
    int n_type_changed = 0;
    int n_quantized_output = 0;

    // Allocate a scratch ggml context for creating modified tensor descriptors.
    ggml_init_params scratch_params = {ggml_tensor_overhead() * (size_t)n_tensors + 1024, nullptr, true};
    ggml_context* ctx_scratch = ggml_init(scratch_params);

    // Normally lm_head / tok_emb / lang_emb are kept at input precision (they are
    // sampling/argmax-critical). CRISPASR_QUANT_LMHEAD=1 lets the caller quantize
    // lm_head too, for measuring its impact (e.g. the TADA aligner, whose forced
    // alignment is robust to logit rounding).
    const bool allow_lmhead = []() {
        const char* e = std::getenv("CRISPASR_QUANT_LMHEAD");
        return e && *e && *e != '0';
    }();

    for (int i = 0; i < n_tensors; i++) {
        const char* name = gguf_get_tensor_name(ctx_in, i);
        struct ggml_tensor* t = ggml_get_tensor(ctx_in_ggml, name);

        if (is_nemotron_fa) {
            const auto shape = nemotron_fa::encoder_quant_matrix(name);
            target_types[i] = shape.in ? qtype : t->type;
            if (shape.in) {
                auto* t_out = ggml_new_tensor_2d(ctx_scratch, qtype, shape.in, shape.out);
                ggml_set_name(t_out, name);
                gguf_add_tensor(ctx_out, t_out);
                ++n_type_changed;
                ++n_quantized_output;
            } else {
                gguf_add_tensor(ctx_out, t);
            }
            continue;
        }

        std::string sname(name);
        bool is_weight = (sname.find("weight") != std::string::npos) ||
                         (sname.size() >= 2 && sname.substr(sname.size() - 2) == "_w") ||
                         (sname.size() >= 2 && sname.substr(sname.size() - 2) == ".w") ||
                         (sname.find("_proj") != std::string::npos) || (sname.find(".gate") != std::string::npos) ||
                         (sname.find(".up") != std::string::npos) || (sname.find(".wo") != std::string::npos) ||
                         (sname.find(".heads.") != std::string::npos) ||
                         // SwiGLU MLP (.w1/.w2/.w3) and attention QKV (.wq/.wk/.wv) — irodori-tts, f5-tts
                         (sname.size() >= 3 && sname[sname.size() - 3] == '.' && sname[sname.size() - 2] == 'w' &&
                          sname[sname.size() - 1] >= '1' && sname[sname.size() - 1] <= '9') ||
                         (sname.find(".wq") != std::string::npos) || (sname.find(".wk") != std::string::npos) ||
                         (sname.find(".wv") != std::string::npos);
        // FastConformer conv pointwise weights ship as 3D conv tensors
        // (1, d, N), which the 2D-only rule skips — so they stayed F16 even
        // in Q8_0/Q4_K models and ran on the slow CPU F16 mul_mat path
        // (issue #81). Every consumer does reshape_2d + mul_mat, so quantize
        // them as their 2D (d, N) equivalent. Runtimes repack pre-existing
        // GGUFs at load (core_conformer::repack_conv_pw_q8).
        auto ends_with = [&sname](const char* suf) {
            const size_t n = strlen(suf);
            return sname.size() >= n && sname.compare(sname.size() - n, n, suf) == 0;
        };
        const bool pw_conv3d =
            ggml_n_dims(t) == 3 && t->ne[0] == 1 && (ends_with("conv.pw1.weight") || ends_with("conv.pw2.weight"));
        // CREPE conv1d kernels are 3D (K, IC, OC) — allow them through the
        // 2D-only gate, but quantize at the DECLARED ne[0] = K, not the K*IC
        // matmul row. See the is_crepe note above for why.
        const bool crepe_conv3d =
            is_crepe && ggml_n_dims(t) == 3 && sname.rfind("conv", 0) == 0 && ends_with(".weight");
        // Nemotron-H MoE banks are [input, output, expert], not convolution
        // kernels. Each expert row has the same quantization layout as a 2-D
        // matrix; retain all dimensions and process every row in the writer.
        const bool moe_expert3d = is_nemotron_h_moe && ggml_n_dims(t) == 3 && ends_with("_exps.weight");
        const bool ok_dims = (ggml_n_dims(t) == 2) || pw_conv3d || crepe_conv3d || moe_expert3d ||
                             ((is_firered || is_ecapa) && ggml_n_dims(t) >= 2);
        const int64_t ncols = pw_conv3d ? t->ne[1] : t->ne[0];
        row_lens[i] = ncols;

        // Source may be F32/F16 OR already quantized. Accepting a quantized
        // source lets us re-quantize a big model straight from its q8_0 GGUF
        // (dequantized to F32 in the write loop, then re-quantized to the
        // target) instead of needing the full F16/F32 base on disk — q8_0 is
        // ~lossless (cos ~0.9998) so q8→f32→q4 ≈ f32→q4, and the q8_0 is a
        // fraction of the download. Matters here because several backends
        // (ark-asr 3B, …) have F16 bases too large for the local disks.
        const bool src_ok = (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || ggml_is_quantized(t->type));
        bool should_quantize =
            ggml_is_quantized(qtype) && src_ok && ok_dims && is_weight && (sname.find("norm") == std::string::npos) &&
            (granite_quant_all || sname.find("proj.") != 0) &&
            !(is_mini_bs_roformer && (sname.find("freq_domain_model.mask_model.band_split.") == 0 ||
                                      sname.find("freq_domain_model.mask_model.mask_estimator.") == 0)) &&
            !(is_voice_isolator &&
              (sname.find("encoders.") == 0 || sname.find("denoise_decoder.") == 0 ||
               sname.find("lookahead_embedding") == 0 || sname.find("conv1d") != std::string::npos)) &&
            // CREPE: allow-list, not a deny-list — only the conv kernels and the
            // dense classifier matrix. conv*.bias / conv*_BN.scale / .offset /
            // classifier.bias stay F32 (per-channel affines; see is_crepe note).
            !(is_crepe && !(crepe_conv3d || sname == "classifier.weight")) &&
            // TabCNN: keep head.weight (the 128->126 output layer) at source
            // precision. Only TWO tensors are quantizable here at all -- the conv
            // stack is 3x3 so ne0=3, far below any block size -- and head.weight
            // is 16 k of 834 k params, so preserving it costs ~1.6 % of the file.
            // Measured on EGSet12 track 01 against JAMS ground truth with BOTH
            // quantized: f16 F1 0.7732 (100 % argmax agreement, free),
            // q8_0 0.7676 (-0.0057), q4_0 0.7153 (-0.0579). The output layer
            // directly determines the 21-way per-string softmax, so it is the
            // wrong place to spend precision.
            //
            // NOTE k-quants are IMPOSSIBLE for this model: no tensor has
            // ne0 % 256 == 0 (dense0.weight is 5952; 5952 % 256 == 64), so
            // `--q4_k` silently falls back to Q4_0. That fallback is why the q4
            // row costs so much -- it is Q4_0, not a k-quant.
            !(is_tabcnn && sname == "head.weight") &&
            !(is_cohere_v2 && (sname.rfind("ctc.", 0) == 0 || sname.rfind("wb.", 0) == 0)) &&
            // Supertonic-3: allow-list vf.*/voc.* (see is_supertonic note).
            !(is_supertonic && !(sname.rfind("vf.", 0) == 0 || sname.rfind("voc.", 0) == 0)) &&
            !(is_granite_family && !granite_quant_all && sname.find("enc.") == 0) &&
            !(granite_yarn && !granite_quant_all && sname == "token_embd.weight") &&
            !(granite_yarn_q4 &&
              ((!allow_lmhead && sname == "output.weight") ||
               (sname.rfind("blk.", 0) == 0 && (ends_with(".attn_v.weight") || ends_with(".ffn_down.weight"))))) &&
            // MOSS-Audio: keep encoder + adapter + deepstack at F16
            !(arch == "moss_audio" &&
              (sname.find("enc.") == 0 || sname.find("adapter.") == 0 || sname.find("deepstack.") == 0)) &&
            // Hojo-ASR: keep the audio tower (enc.*), the whole Conformer
            // adapter + ln_speech, and the TIED token embedding at F16.
            // `llm.embed.weight` doubles as the output head, so quantizing it
            // corrupts both the input embeddings and every logit. The adapter is
            // only 136 M params but carries the entire speech→LM projection and
            // includes 3-D Conv1d weights (ne0 = 1) that no k-quant block fits.
            !(arch == "hojo_asr" && (sname.find("enc.") == 0 || sname.find("adapter.") == 0 ||
                                     sname.find("ln_speech.") == 0 || sname == "llm.embed.weight")) &&
            // MOSS-Transcribe: keep encoder + adapter at F16
            // MOSS-Transcribe: keep the audio encoder + adapter at F16, and the
            // TIED token embedding at F16 — `llm.embed.weight` doubles as the
            // output head (lm_head = embed), so quantizing it to q4_k corrupts
            // both the input embeddings and every output logit.
            !(arch == "moss_transcribe" &&
              (sname.find("enc.") == 0 || sname.find("adapter.") == 0 || sname == "llm.embed.weight")) &&
            // MOSS-Transcribe-Diarize: keep encoder + adaptor at F16, and the
            // tied token embedding (token_embd.weight = lm_head).
            !(arch == "moss_transcribe_diarize" &&
              (sname.find("enc.") == 0 || sname.find("adaptor.") == 0 || sname == "token_embd.weight")) &&
            // Voxtral-TTS: keep the semantic VQ codebook (256-d rows — quantizing
            // corrupts the codec's per-frame lookup), the preset voice conditioning
            // embeddings, and the tiny FM input projection at F16/F32.
            !(arch == "voxtral_tts" &&
              (sname == "codec.semantic_cb.weight" || sname.find("voice.") == 0 || sname.find("fm.input_proj") == 0)) &&
            // Confucius4-TTS: keep the baked speaker encoders at source precision.
            // T2S ECAPA (speaker_encoder.*) makes the single condition_emb prefix
            // slot; S2A CAMPPlus (campplus.*) makes the 192-d style vector — both
            // are tiny and load-bearing (a wrong style vector shifts the whole
            // CFG-conditioned ODE).
            !(arch.find("confucius4") != std::string::npos &&
              (sname.find("speaker_encoder.") == 0 || sname.find("campplus.") == 0)) &&
            !(sname.find("cls.") == 0 && ggml_nelements(t) < 65536) && (sname.find("enc_proj.") != 0) &&
            (allow_lmhead || (sname.find("lm_head.") != 0)) && (sname.find("tok_emb.") != 0) &&
            (sname.find("lang_emb.") != 0) &&
            !(is_chatterbox && (sname.find("s3.v.") == 0 || sname.find("conds.") == 0 || sname.find("ve.") == 0 ||
                                sname.find("t3.text_emb") == 0 || sname.find("t3.speech_emb") == 0 ||
                                sname.find("t3.wpe") == 0 || sname.find("t3.text_pos_emb") == 0 ||
                                sname.find("t3.speech_pos_emb") == 0 || sname.find("t3.cond.") == 0)) &&
            !(is_cosyvoice3 &&
              (sname == "cosyvoice3.speech_embd.weight" || sname == "cosyvoice3.speech_lm_head.weight" ||
               sname == "cosyvoice3.flow.input_embd.w" || sname == "cosyvoice3.flow.spk_affine.w" ||
               sname == "cosyvoice3.s3tok.fsq.proj.w")) &&
            !(is_f5tts && !(sname.find("f5.blk.") == 0 &&
                            (sname.find(".attn_") != std::string::npos || sname.find(".ffn_") != std::string::npos))) &&
            !(is_acestep_dit && !acestep_quant_all &&
              (sname.find("decoder.time_embed.") == 0 || sname.find("decoder.time_embed_r.") == 0 ||
               sname.find("decoder.condition_embedder.") == 0 || sname.find("decoder.proj_in.") == 0 ||
               sname.find("decoder.proj_out.") == 0)) &&
            !(is_fireredtts3 &&
              (sname.find("frt.dit") == 0 || sname.find("frt.penc.") == 0 || sname.find("frt.spk_proj_") == 0 ||
               sname.find("frt.stop_head.") == 0 || sname.find("frt.llm.tok_emb.") == 0 ||
               sname.find("frt.dprompt.") == 0 || sname.find("frt.enc.in_proj") == 0 ||
               sname.find("frt.enc.out_proj.") == 0 || sname.find("frt.dec.in_proj.") == 0 ||
               sname.find("frt.dec.istft_") == 0 || sname.find("campp.") == 0)) &&
            !(is_dots_tts && (sname.find("dots.dit.") == 0 || sname.find(".adaln.") != std::string::npos ||
                              sname.find("dots.hidden_proj.") == 0 || sname.find("dots.latent_proj.") == 0 ||
                              sname.find("dots.coordinate_proj.") == 0 || sname.find("dots.xvec_proj.") == 0 ||
                              sname.find("dots.eos_proj.") == 0 || sname.find("dots.llm.tok_emb.") == 0 ||
                              sname.find("dots.latent_stats.") == 0 || sname.find("dots.penc.in_proj.") == 0 ||
                              sname.find("dots.penc.out_proj.") == 0 || sname.find("dots.penc.ds_conv.") == 0)) &&
            !(is_qwen3_tts && (sname.find("speaker.") == 0 || sname.find("code_pred.token_embd") == 0 ||
                               sname.find("code_pred.output") == 0 || sname.find("code_pred.small_to_mtp") == 0 ||
                               sname.find("talker.token_embd") == 0 || sname.find("talker.text_proj") == 0 ||
                               sname.find("talker.codec_bridge") == 0)) &&
            // moss-tts-local (4B) additionally keeps the 1-layer local/depth
            // transformer (local.*) and its binary stop head (moss.local_text_head)
            // at F16 — precision-sensitive, run n_vq times per frame. (8B has no
            // such tensors, so these terms are inert there.)
            !(is_moss_tts && (sname.find("llm.embed") == 0 || sname.find("llm.lm_head") == 0 ||
                              sname.find("moss.audio_embed") == 0 || sname.find("moss.audio_head") == 0 ||
                              sname.find("local.") == 0 || sname.find("moss.local_text_head") == 0)) &&
            !(is_parler && sname.find("dac.") == 0) &&
            !(is_dia && (sname.find("embedding") != std::string::npos || sname.find("audio_encoder") == 0)) &&
            // VibeVoice: keep the trajectory/control stack — diffusion head
            // (pred.*), acoustic/semantic connectors (at_conn.*, se_conn.*), EOS
            // classifier (tts_eos.*), speech-type table (tts_types.*) — at source
            // precision (see is_vibevoice note). The VAE decoder (at_dec.*/st_dec.*)
            // is intentionally left quantizable.
            !(is_vibevoice && !vibevoice_quant_all &&
              (sname.find("pred.") == 0 || sname.find("at_conn.") == 0 || sname.find("se_conn.") == 0 ||
               sname.find("tts_eos.") == 0 || sname.find("tts_types.") == 0)) &&
            // A/B gate for #426. The streaming checkpoint recomputes this
            // frontend for every 3.47 s window, so frontend drift compounds
            // across persistent decoder state. Kaggle parity decides whether
            // the published Q4 needs these encoder tensors retained at F16.
            !(vibevoice_asr_frontend_f16 && (sname.find("at_enc.") == 0 || sname.find("st_enc.") == 0)) &&
            !(is_breeze &&
              (sname == "backbone.audio_embd.weight" || sname == "backbone.codebook0_head.weight" ||
               sname.rfind("depth.cb_head.", 0) == 0 || sname == "te_proj.weight" ||
               sname == "depth.projection.weight" || (!breeze_quant_text_embd && sname == "te.token_embd.weight"))) &&
            !(is_zonos && (sname.find("heads.") == 0 || sname.find("embeddings.") == 0 ||
                           sname.find("prefix_conditioner.") == 0)) &&
            !(is_bark &&
              (sname.find("token_embd") != std::string::npos || sname.find("pos_embd") != std::string::npos ||
               (sname.find("output") != std::string::npos && sname.find("attn_output") == std::string::npos) ||
               sname.find("encodec.") == 0)) &&
            !(is_lfm2_audio && (sname.find("lfm.embed_tokens") == 0 || sname.find("lfm.embedding_norm") == 0 ||
                                sname.find("audio_embd.") == 0 || sname.find("adapter.") == 0 ||
                                sname.find("mimi.") == 0 || sname.find("encoder.") == 0 ||
                                sname.find("depth.codebook.") == 0 || sname.find("preprocessor.") == 0)) &&
            !(is_lfm3_audio &&
              (sname.find("enc.ds.") == 0 || sname.find("mel.") == 0 || sname.find("proj.") == 0 ||
               ends_with(".conv.kernel") || ends_with(".attn.gate.weight") || sname == "tts.depth.mask_embd")) &&
            !(is_pokka && (sname.find("mimi.") == 0 || sname.find("voice.") == 0 || sname.find("frontend.") == 0 ||
                           sname == "flow_lm.conditioner.embed.weight" || sname == "flow_lm.input_linear.weight" ||
                           sname == "flow_lm.speaker_proj.weight" || sname.find("flow_lm.out_eos.") == 0 ||
                           sname.find("flow_lm.flow_net.input_proj.") == 0 ||
                           sname.find("flow_lm.flow_net.final_layer.linear.") == 0 ||
                           sname.find(".time_embed.") != std::string::npos)) &&
            !(is_mini_omni2 &&
              (sname.find("audio.") == 0 || sname.find("adapter.") == 0 || sname.find("llm.token_embd") == 0)) &&
            !(is_omnivoice && (sname.find("audio_embd") == 0 || sname.find("audio_output") == 0 ||
                               sname.find("llm.token_embd") == 0)) &&
            !(is_canary_qwen &&
              (sname.find("encoder.") == 0 || sname.find("preprocessor.") == 0 || sname.find("proj.") == 0 ||
               sname == "token_embd.weight" || sname == "output.weight")) &&
            !(is_orpheus && sname.find("talker.token_embd") == 0) &&
            !(is_arkasr && (sname.find("dec.embed.") == 0 || sname.find("enc.") == 0 || sname.find("adapter.") == 0)) &&
            // Whisper-VAD-EncDec: encoder.embed_positions.weight is a per-position
            // lookup table — quantizing it to Q4_K adds noise to every frame's
            // position signal and forces a per-graph dequant at runtime (Metal
            // can't cast k-quant → the pos_emb get_rows workaround, #305). Keep it
            // at F16 like every other positional embedding.
            !(is_whisper_vad && sname == "encoder.embed_positions.weight") &&
            // Sidon: relative-position lookup table + the input feature
            // projection stay at source precision (see the is_sidon note above).
            !(is_sidon && (sname.find("self_attn.distance_embedding.") != std::string::npos ||
                           sname.find("feature_projection.projection.") != std::string::npos ||
                           sname == "readout.head.2.weight")) &&
            !(is_higgs && (sname == "token_embd.weight" || sname == "output.weight")) &&
            !(is_miotts && sname.find("codec.") == 0) &&
            !(is_arktts &&
              (sname.find("codec.") == 0 || sname == "embeddings.weight" || sname.find("codebook_embeddings") == 0 ||
               sname.find("fast_embeddings") == 0 || sname.find("fast_output") == 0)) &&
            !(is_parakeet && parakeet_is_rnnt && !parakeet_quant_all &&
              (sname.find("joint.") == 0 || sname.find("decoder.embed") == 0)) &&
            !(is_nemotron && !nemotron_quant_all &&
              (sname.find("joint.") == 0 || sname.find("decoder.embed") == 0 || sname.find("prompt_kernel.") == 0)) &&
            // encoder.pre.* stays unquantized for the same reason it is F32 in the
            // converter: the mel is un-normalized log-mel, so the subsampling convs
            // carry large values whose rounding error cascades through all 16 blocks.
            !(is_gigaam && !gigaam_quant_all &&
              (sname.find("joint.") == 0 || sname.find("decoder.") == 0 || sname.find("head.ctc.") == 0 ||
               sname.find("encoder.pre.") == 0 || sname.find("preprocessor.") == 0 || sname.find("lang.") == 0)) &&
            !(t5_keep_embed && (sname.find("shared.embed") == 0 || sname.find("lm_head") == 0)) &&
            !(is_marian && std::any_of(marian_keep.begin(), marian_keep.end(),
                                       [&](const std::string& k) { return sname.find(k) != std::string::npos; })) &&
            !(is_tada && !tada_quant_all && (sname.find("talker.token_embd") == 0 || sname.find("tada.") == 0)) &&
            ([&]() {
                if (!is_tada || tada_quant_all || (tada_keep_head == 0 && tada_keep_tail == 0))
                    return true;
                if (sname.rfind("talker.blk.", 0) != 0)
                    return true;
                int idx = 0;
                size_t p = strlen("talker.blk.");
                while (p < sname.size() && sname[p] >= '0' && sname[p] <= '9') {
                    idx = idx * 10 + (sname[p] - '0');
                    p++;
                }
                if (p == strlen("talker.blk."))
                    return true;
                const bool in_head = idx < tada_keep_head;
                const bool in_tail = tada_keep_tail > 0 && idx >= std::max(0, tada_n_layers - tada_keep_tail);
                return !(in_head || in_tail);
            }()) &&
            ([&]() {
                if (!is_omniasr_ctc || omniasr_quant_all ||
                    (omniasr_head_cutoff == 0 && omniasr_tail_cutoff >= omniasr_n_enc))
                    return true;
                if (sname.size() < 5 || sname.compare(0, 4, "enc.") != 0)
                    return true;
                int idx = 0;
                size_t p = 4;
                while (p < sname.size() && sname[p] >= '0' && sname[p] <= '9') {
                    idx = idx * 10 + (sname[p] - '0');
                    p++;
                }
                if (p == 4)
                    return true;
                const bool in_head = idx < omniasr_head_cutoff;
                const bool in_tail = idx >= omniasr_tail_cutoff;
                return !(in_head || in_tail);
            }());

        // Determine actual quant type with row-size fallback
        ggml_type qt = qtype;
        bool row_fallback = false;
        bool unsupported_row = false;
        if (should_quantize && ncols % ggml_blck_size(qt) != 0) {
            ggml_type fallback = GGML_TYPE_COUNT;
            switch (qtype) {
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                fallback = GGML_TYPE_Q4_0;
                break;
            case GGML_TYPE_Q5_K:
                fallback = GGML_TYPE_Q5_0;
                break;
            case GGML_TYPE_Q6_K:
                fallback = GGML_TYPE_Q8_0;
                break;
            // IQ4_XS uses 256-wide super-blocks; fall back to IQ4_NL (32-wide,
            // same 4-bit non-linear codebook) when the row isn't 256-aligned,
            // then to legacy Q4_0 if it isn't 32-aligned either.
            case GGML_TYPE_IQ4_XS:
                fallback = GGML_TYPE_IQ4_NL;
                break;
            case GGML_TYPE_IQ4_NL:
                fallback = GGML_TYPE_Q4_0;
                break;
            default:
                break;
            }
            if (is_scnet && qtype == GGML_TYPE_Q4_K)
                fallback = GGML_TYPE_Q8_0;
            // Moonshine: rows of 288, 320 or 416. On 150 FLEURS clips Q4_0 costs 1 to 5 points of WER (tiny 18.2 instead of
            // 13.0 %), Q8_0 nothing, at the same speed. Q5_0 made base loop in three clips.
            if (arch.rfind("moonshine", 0) == 0 && ggml_blck_size(qtype) == ggml_blck_size(GGML_TYPE_Q4_K))
                fallback = GGML_TYPE_Q8_0;
            if (fallback != GGML_TYPE_COUNT && ncols % ggml_blck_size(fallback) == 0) {
                qt = fallback;
                row_fallback = true;
            } else {
                should_quantize = false;
                unsupported_row = true;
            }
        }

        // Also handle granite enc F32→F16 downcast
        bool granite_f16 =
            !should_quantize && granite_enc_to_f16 && t->type == GGML_TYPE_F32 && sname.find("enc.") == 0 &&
            sname.find("norm") == std::string::npos && sname.find("running_mean") == std::string::npos &&
            sname.find("running_var") == std::string::npos && sname.find("rel_pos") == std::string::npos &&
            sname.find("conv_bn") == std::string::npos && ggml_n_dims(t) == 2;

        if (should_quantize) {
            target_types[i] = qt;
        } else if (granite_f16) {
            target_types[i] = GGML_TYPE_F16;
        } else {
            target_types[i] = t->type;
        }

        // Unlike the axial transformer, these projections carry a compressed
        // temporal representation or select a stem. Keep them at least Q8_0
        // when producing a lower-bit artifact; norms/probes/registers and
        // unsupported row widths retain their original unquantized storage.
        const bool mini_bs_q8_floor =
            is_mini_bs_roformer &&
            (sname.find("freq_domain_model.freq_pooling.") == 0 || sname.find("freq_domain_model.time_pooling.") == 0 ||
             sname.find("freq_domain_model.mask_model.time_conv.") == 0 ||
             sname.find("freq_domain_model.mask_model.time_deconv.") == 0);
        if (mini_bs_q8_floor && should_quantize && ggml_is_quantized(target_types[i]) &&
            target_types[i] != GGML_TYPE_Q8_0) {
            target_types[i] = (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) ? GGML_TYPE_Q8_0 : t->type;
        }

        // The final SCNet spectral reconstruction needs these four matrices
        // at F16: quantizing them failed the original-checkpoint raw stem gates.
        // Keep the earlier decoder quantized, and let explicit overrides below
        // remain authoritative for separately measured experiments.
        const bool scnet_reconstruction_f16 =
            is_scnet && (qtype == GGML_TYPE_Q8_0 || qtype == GGML_TYPE_Q4_K) && ggml_n_dims(t) == 2 &&
            (sname == "decoder.2.0.conv.weight" || sname == "decoder.2.1.convtrs.0.weight" ||
             sname == "decoder.2.1.convtrs.1.weight" || sname == "decoder.2.1.convtrs.2.weight");
        if (scnet_reconstruction_f16)
            target_types[i] = GGML_TYPE_F16;

        // ACE-Step 1.5 Turbo DiT sub-8-bit mixed precision (Q4_K_M-style):
        // protect entry/exit layers at Q8_0 and outlier-heavy projections at Q6_K.
        if (is_acestep_dit && !acestep_quant_all && should_quantize && ggml_is_quantized(target_types[i]) &&
            target_types[i] != GGML_TYPE_Q8_0) {
            const bool is_entry_exit = (sname.find("decoder.layers.0.") == 0 || sname.find("decoder.layers.23.") == 0);
            const bool is_sensitive_proj = (sname.find(".cross_attn.o_proj.weight") != std::string::npos ||
                                            sname.find(".self_attn.v_proj.weight") != std::string::npos ||
                                            sname.find(".mlp.down_proj.weight") != std::string::npos);
            if (is_entry_exit) {
                target_types[i] = (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) ? GGML_TYPE_Q8_0 : t->type;
            } else if (is_sensitive_proj && target_types[i] != GGML_TYPE_Q6_K) {
                if (ncols % ggml_blck_size(GGML_TYPE_Q6_K) == 0)
                    target_types[i] = GGML_TYPE_Q6_K;
                else if (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0)
                    target_types[i] = GGML_TYPE_Q8_0;
            }
        }

        // VT04 — MOSS-TTS-Local (4B, 36L Qwen3 + 1L depth transformer) sub-8-bit
        // mixed-precision protection against Q4_K long-form stop-head runaway:
        // keep entry/exit backbone layers feeding `local.*` + `moss.local_text_head`
        // at Q8_0 and promote KV-value / FFN-down projections to Q6_K.
        // Opt out for A/B comparison with CRISPASR_MOSS_LOCAL_QUANT_ALL=1.
        if (is_moss_tts_local && !moss_local_quant_all && should_quantize && ggml_is_quantized(target_types[i]) &&
            target_types[i] != GGML_TYPE_Q8_0) {
            const bool is_boundary_blk =
                (sname.find("llm.blk.0.") == 0 || sname.find("llm.blk.34.") == 0 || sname.find("llm.blk.35.") == 0);
            const bool is_sensitive_proj = (sname.find(".attn.v.weight") != std::string::npos ||
                                            sname.find(".ffn.down.weight") != std::string::npos);
            if (is_boundary_blk) {
                target_types[i] = (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) ? GGML_TYPE_Q8_0 : t->type;
            } else if (is_sensitive_proj && target_types[i] != GGML_TYPE_Q6_K) {
                if (ncols % ggml_blck_size(GGML_TYPE_Q6_K) == 0)
                    target_types[i] = GGML_TYPE_Q6_K;
                else if (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0)
                    target_types[i] = GGML_TYPE_Q8_0;
            }
        }

        // Qwen3-ASR audio-tower Q8_0 floor (see is_qwen3_asr note above).
        // Applies only when the chosen type is a sub-8-bit quant; Q8_0 and
        // unquantized targets pass through. Rows not 32-aligned keep source.
        if (is_qwen3_asr && !qwen3asr_quant_audio && sname.find("audio.") == 0 && should_quantize &&
            ggml_is_quantized(target_types[i]) && target_types[i] != GGML_TYPE_Q8_0) {
            target_types[i] = (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) ? GGML_TYPE_Q8_0 : t->type;
        }

        // Qwen3-ASR sub-6-bit recipe (see qwen3asr_plain_q4 above).
        // Keyed on the requested type, not target_types[i]: the audio floor
        // above has already moved the front-end projections to Q8_0.
        if (is_qwen3_asr && !qwen3asr_plain_q4 && should_quantize && ggml_is_quantized(qtype) &&
            qtype != GGML_TYPE_Q8_0 && qtype != GGML_TYPE_Q6_K && ggml_is_quantized(target_types[i])) {
            const bool llm_sensitive =
                sname.rfind("blk.", 0) == 0 &&
                (sname.size() >= 14 &&
                 (sname.compare(sname.size() - 14, 14, ".attn_v.weight") == 0 ||
                  (sname.size() >= 16 && sname.compare(sname.size() - 16, 16, ".ffn_down.weight") == 0)));
            if (llm_sensitive && target_types[i] != GGML_TYPE_Q8_0 && ncols % ggml_blck_size(GGML_TYPE_Q6_K) == 0)
                target_types[i] = GGML_TYPE_Q6_K;
            if (sname == "audio.conv_out.weight" || sname == "audio.proj1.weight" || sname == "audio.proj2.weight")
                target_types[i] = GGML_TYPE_F16;
        }

        // Parler decoder Q8_0 floor (see is_parler note above).
        if (is_parler && sname.rfind("dec.", 0) == 0 && should_quantize && ggml_is_quantized(target_types[i])) {
            target_types[i] = (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) ? GGML_TYPE_Q8_0 : t->type;
        }

        // Q8_0 floor of CTC heads and TDT joints (see ctc_or_tdt_floor above).
        if (ctc_or_tdt_floor && should_quantize && ggml_is_quantized(target_types[i]) &&
            (sname == "ctc.weight" || sname.rfind("joint.", 0) == 0 || sname.rfind("decoder.embed", 0) == 0)) {
            target_types[i] = (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) ? GGML_TYPE_Q8_0 : t->type;
        }

        // Q4_K floor of Gemma 4's layers (see is_gemma4 above).
        if (is_gemma4 && should_quantize && (target_types[i] == GGML_TYPE_Q2_K || target_types[i] == GGML_TYPE_Q3_K) &&
            (sname.rfind("llm.layers.", 0) == 0 || sname.rfind("audio.", 0) == 0)) {
            target_types[i] = GGML_TYPE_Q4_K;
        }

        // Hikari causal encoder Q8_0 floor (see is_hikari note above).
        // Preserves encoder cosine parity and prevents WAIT-margin collapse in Q4_K.
        if (is_hikari && !hikari_quant_encoder && sname.find("enc.") == 0 && should_quantize &&
            ggml_is_quantized(target_types[i]) && target_types[i] != GGML_TYPE_Q8_0) {
            target_types[i] = (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) ? GGML_TYPE_Q8_0 : t->type;
        }

        // LFM3-Audio floors (see is_lfm3_audio note above). The tied embedding /
        // lm_head goes to Q6_K for any quant below it (Q8_0 and Q6_K pass
        // through); the encoder matmuls go to Q8_0. Rows that do not fit keep
        // their source precision.
        if (is_lfm3_audio && should_quantize && ggml_is_quantized(target_types[i])) {
            if (sname == "llm.tok_embd.weight" && target_types[i] != GGML_TYPE_Q8_0 &&
                target_types[i] != GGML_TYPE_Q6_K) {
                target_types[i] = (ncols % ggml_blck_size(GGML_TYPE_Q6_K) == 0)   ? GGML_TYPE_Q6_K
                                  : (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) ? GGML_TYPE_Q8_0
                                                                                  : t->type;
            } else if (sname.find("enc.blk.") == 0 && target_types[i] != GGML_TYPE_Q8_0) {
                target_types[i] = (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) ? GGML_TYPE_Q8_0 : t->type;
            }
        }

        // Pokka Vocos Q8_0 floor (see is_pokka note above).
        if (is_pokka && should_quantize && sname.find("vocos.") == 0 && ggml_is_quantized(target_types[i]) &&
            target_types[i] != GGML_TYPE_Q8_0) {
            target_types[i] = (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) ? GGML_TYPE_Q8_0 : t->type;
        }

        // Chatterbox Multilingual V3 Q4 quality floor. The S3Tokenizer output
        // is reused twice by native voice cloning (T3 speech prompt and S3Gen
        // prompt tokens), so its error affects both speaker conditioning and
        // the generated mel. Against the pinned official V3 Python path, a Q8
        // tokenizer floor improves proj-down cosine 0.999477 -> 0.999929 and
        // downstream T3 conditioning 0.9855 -> 0.9951. Keep the T3 sampling
        // head at Q8 too: it directly ranks 8194 speech tokens and costs only
        // ~4 MB. Q8/F16 targets are unchanged; unsupported row widths retain
        // their source precision.
        const bool chatterbox_q8_floor =
            is_chatterbox && (sname.find("s3.tok.") == 0 || sname == "t3.speech_head.weight");
        if (chatterbox_q8_floor && should_quantize && ggml_is_quantized(target_types[i]) &&
            target_types[i] != GGML_TYPE_Q8_0) {
            target_types[i] = (ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) ? GGML_TYPE_Q8_0 : t->type;
        }

        // VibeVoice TTS: two floors of Q8_0, each read back with ASR or compared by samples (Realtime 0.5B, as q4_k).
        // The language models of Realtime 0.5B are 896 wide, which no K-quant tiles. In Q4_0, with only ffn.down in
        // Q4_K, the end-of-speech score stays just below its threshold: 21 errors in 660 words, 12 with those Q4_0
        // matrices in Q8_0, 5 with all of them, 7 in F16.
        // Stages 1 to 6 of the acoustic decoder are 17 MB more in Q8_0; its audio is then 26 instead of 21 dB from F16.
        const bool vibevoice_q8_floor =
            is_vibevoice && !vibevoice_quant_all &&
            ((vibevoice_narrow_lm && (sname.find("lm.layers.") == 0 || sname.find("tts_lm.layers.") == 0)) ||
             (sname.find("at_dec.s.") == 0 && sname.find("at_dec.s.0.") != 0));
        if (vibevoice_q8_floor && should_quantize && ggml_is_quantized(target_types[i]) &&
            ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) {
            target_types[i] = GGML_TYPE_Q8_0;
        }

        // Tiny-Voca TTS floor (see the tiny-voca note near is_tiny_voca above).
        // Every 2-D matmul row is 192 or 640 wide, so no K-quant tiles them:
        // Q6_K/Q5_K/Q4_K fall back to Q8_0/Q5_0/Q4_0. Measured on the pinned
        // probe (docs/validation/tiny-voca-20261231.md): Q4_0/Q4_K acoustic
        // cosine 0.70, 5 durations drifted, English ASR 1/110 vs 0/110. Keep
        // the 44 block matmuls at F16 and the eight small projection/embedding
        // matrices (tokens, stress, voices, frame_voices, duration.out,
        // prosody_head, vocoder.harmonic, vocoder.noise) at F32 for every
        // sub-8-bit request: waveform cos 0.9993 male / 0.9998 female, exact
        // durations, ASR tokens equal to F32, 13.6 MB. Q8_0 / Q6_K (-> Q8_0)
        // / F16 requests pass through unchanged. --tensor-type still wins.
        if (is_tiny_voca && should_quantize && ggml_is_quantized(target_types[i]) &&
            target_types[i] != GGML_TYPE_Q8_0 && target_types[i] != GGML_TYPE_F16) {
            const bool block_matmul =
                sname.find(".blocks.") != std::string::npos && ends_with(".weight") &&
                (sname.find(".attention.") != std::string::npos || sname.find(".expand.") != std::string::npos ||
                 sname.find(".project.") != std::string::npos);
            target_types[i] = block_matmul ? GGML_TYPE_F16 : GGML_TYPE_F32;
        }

        // FastConformer conv pointwise Q8_0 floor: sub-8-bit quants are both
        // lossier and slower than Q8_0 on CPU for these matmul shapes, and
        // Q8_0 here makes newly-quantized GGUFs byte-match what
        // core_conformer::repack_conv_pw_q8 produces at load from old files.
        if (pw_conv3d && should_quantize && ggml_is_quantized(target_types[i]) && target_types[i] != GGML_TYPE_Q8_0 &&
            ncols % ggml_blck_size(GGML_TYPE_Q8_0) == 0) {
            target_types[i] = GGML_TYPE_Q8_0;
        }
        // Idempotency for already-fixed GGUFs: their conv pw is 2D Q8_0, so
        // pw_conv3d no longer matches and a sub-8-bit re-run would silently
        // down-quantize the floor above to a k-quant. Keep Q8_0.
        if (!pw_conv3d && ggml_n_dims(t) == 2 && t->type == GGML_TYPE_Q8_0 && should_quantize &&
            ggml_is_quantized(target_types[i]) && target_types[i] != GGML_TYPE_Q8_0 &&
            (ends_with("conv.pw1.weight") || ends_with("conv.pw2.weight"))) {
            target_types[i] = GGML_TYPE_Q8_0;
        }

        // Greek MMS. The VITS embedding is the only Q8 candidate and loses
        // waveform parity. Nano's pointwise decoder projections tolerate F16,
        // but Q8 changes pitch enough to corrupt phase. See docs/mms-grc.md.
        if (piper_frontend == "mms" && sname == "enc_p.emb.weight") {
            target_types[i] = t->type;
        } else if (piper_frontend == "sano-mms") {
            const bool pointwise = sname.size() == 7 && sname[0] == 'b' && sname[1] >= '0' && sname[1] <= '4' &&
                                   (ends_with("_p1_w") || ends_with("_p2_w"));
            target_types[i] = pointwise && t->type == GGML_TYPE_F32 ? GGML_TYPE_F16 : t->type;
        }

        // User per-tensor override (--tensor-type <regex>=<type>). First match
        // wins; overrides the arch guards above. An override that would LOWER a
        // <2-D tensor (bias, norm weight) below F32 is skipped, with a note:
        // graphs add those as F32, and ggml's CPU add aborts on F32 + F16
        // (#461: '^locdit\.=f16' turned the LocDiT biases F16 and CPU
        // synthesis crashed; Vulkan happened to tolerate it). An ill-tiled row
        // under a quant override is skipped the same way.
        bool override_applied = false;
        for (size_t r = 0; r < g_type_overrides.size(); r++) {
            if (!std::regex_search(sname, g_type_overrides[r].first))
                continue;
            ggml_type ov = g_type_overrides[r].second;
            if (ggml_n_dims(t) < 2 && ov != GGML_TYPE_F32) { // raising a norm to F32 is fine
                override_skips[r]++;
                break;
            }
            if (ggml_is_quantized(ov)) {
                ggml_type fit = crispasr_row_fit(ov, ncols);
                if (fit == GGML_TYPE_COUNT) {
                    override_skips[r]++;
                    break;
                }
                if (fit != ov) {
                    auto& count = override_fallbacks[{ov, fit}];
                    count.first++;
                    count.second += ggml_nelements(t);
                }
                ov = fit;
            }
            target_types[i] = ov;
            override_applied = true;
            override_hits[r]++;
            break;
        }

        // Count only fallbacks still selected after precision floors and overrides.
        if (row_fallback && !override_applied && target_types[i] == qt) {
            auto& count = row_fallbacks[qt];
            count.first++;
            count.second += ggml_nelements(t);
        }
        // GGUF MoE expert banks use these names. Do not diagnose intentionally
        // preserved conv tensors or an already-matching quantized source as skips.
        if (ggml_is_quantized(qtype) && src_ok && (!ok_dims || unsupported_row) && ggml_n_dims(t) == 3 &&
            ends_with("_exps.weight") && !override_applied && target_types[i] == t->type && t->type != qtype) {
            skipped_expert_banks++;
            skipped_expert_elements += ggml_nelements(t);
        }
        n_type_changed += target_types[i] != t->type;
        n_quantized_output += ggml_is_quantized(target_types[i]);

        // Create a tensor descriptor with the target type for ctx_out
        if (target_types[i] != t->type) {
            struct ggml_tensor* t_out;
            if (pw_conv3d && ggml_is_quantized(target_types[i])) {
                // Quantized as the 2D (d, N) matmul view (see carve-out above).
                t_out = ggml_new_tensor_2d(ctx_scratch, target_types[i], t->ne[1], t->ne[2]);
            } else {
                t_out = ggml_new_tensor(ctx_scratch, target_types[i], ggml_n_dims(t), t->ne);
            }
            ggml_set_name(t_out, name);
            gguf_add_tensor(ctx_out, t_out);
        } else {
            gguf_add_tensor(ctx_out, t);
        }
    }

    for (size_t r = 0; r < g_type_overrides.size(); r++) {
        printf("%s: tensor-type override '%s' → %d tensors", __func__, g_type_override_src[r].c_str(),
               override_hits[r]);
        if (override_skips[r])
            printf(" (%d skipped: <2-D or row width)", override_skips[r]);
        printf("\n");
    }

    for (const auto& entry : row_fallbacks) {
        fprintf(stderr,
                "%s: WARNING — row-width fallback: %d tensors (%lld elements) use %s instead of requested %s; "
                "their rows do not fit %lld-element blocks.\n",
                __func__, entry.second.first, (long long)entry.second.second, ggml_type_name(entry.first),
                ggml_type_name(qtype), (long long)ggml_blck_size(qtype));
    }
    for (const auto& entry : override_fallbacks) {
        fprintf(stderr,
                "%s: WARNING — tensor-type row-width fallback: %d tensors (%lld elements) use %s instead of "
                "override %s; their rows do not fit %lld-element blocks.\n",
                __func__, entry.second.first, (long long)entry.second.second, ggml_type_name(entry.first.second),
                ggml_type_name(entry.first.first), (long long)ggml_blck_size(entry.first.first));
    }
    if (skipped_expert_banks) {
        fprintf(stderr,
                "%s: WARNING — copied %d 3-D expert banks (%lld elements) at source precision; "
                "unsupported dimensions or row widths prevent requested %s quantization.\n",
                __func__, skipped_expert_banks, (long long)skipped_expert_elements, ggml_type_name(qtype));
    }

    // Own contexts before opening either stream so open failures clean up too.
    std::unique_ptr<gguf_context, decltype(&gguf_free)> input_meta(ctx_in, gguf_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> output_meta(ctx_out, gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> input_tensors(ctx_in_ggml, ggml_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> scratch(ctx_scratch, ggml_free);
    auto close_file = [](FILE* file) { fclose(file); };

    // Open input before creating/truncating output, including when the input
    // became unavailable after reading its metadata.
    FILE* fin = fopen(fname_inp.c_str(), "rb");
    if (!fin) {
        fprintf(stderr, "%s: failed to open '%s' for reading\n", __func__, fname_inp.c_str());
        return false;
    }
    std::unique_ptr<FILE, decltype(close_file)> input_file(fin, close_file);

    // Allocate output file
    printf("%s: writing quantized model to '%s'\n", __func__, fname_out.c_str());
    FILE* fout = fopen(fname_out.c_str(), "w+b");
    if (!fout) {
        fprintf(stderr, "%s: failed to open '%s' for writing\n", __func__, fname_out.c_str());
        return false;
    }
    std::unique_ptr<FILE, decltype(close_file)> output_file(fout, close_file);

    const char* function_name = __func__;
    auto output_error = [&](const char* operation) {
        fprintf(stderr, "%s: failed to %s output '%s'\n", function_name, operation, fname_out.c_str());
        return false;
    };
    auto write_output = [&](const void* data, size_t size, const char* operation) {
        if (fwrite(data, 1, size, fout) != size || ferror(fout))
            return output_error(operation);
        return true;
    };
    auto write_padding = [&](size_t size) {
        const uint8_t zeros[GGUF_DEFAULT_ALIGNMENT] = {};
        const size_t pad = GGML_PAD(size, GGUF_DEFAULT_ALIGNMENT) - size;
        return pad == 0 || write_output(zeros, pad, "write tensor padding to");
    };

    // Write metadata placeholder
    const size_t meta_size = gguf_get_meta_size(ctx_out);
    std::vector<uint8_t> meta_data(meta_size, 0);
    if (!write_output(meta_data.data(), meta_size, "write metadata placeholder to"))
        return false;

    const size_t data_offset_in = gguf_get_data_offset(ctx_in);

    std::vector<float> f32_data;
    std::vector<uint8_t> q_data;
    int n_quantized = 0;

    for (int i = 0; i < n_tensors; i++) {
        const char* name = gguf_get_tensor_name(ctx_in, i);
        struct ggml_tensor* t = ggml_get_tensor(ctx_in_ggml, name);

        enum ggml_type type = t->type;
        size_t size = ggml_nbytes(t);
        size_t offset = data_offset_in + gguf_get_tensor_offset(ctx_in, i);

        printf("[%3d/%3d] %-40s - %10s, ", i + 1, n_tensors, name, ggml_type_name(type));

        // Use pre-computed target type from first pass
        ggml_type qtype_used = target_types[i];
        bool quantize = ggml_is_quantized(qtype_used) && (qtype_used != type);

        // Use 64-bit seek to avoid overflow on files > 2 GB (Windows
        // long is 32-bit even on x86_64, wrapping at 2^31).
#ifdef _WIN32
        const int seek_result = _fseeki64(fin, (__int64)offset, SEEK_SET);
#else
        const int seek_result = fseeko(fin, (off_t)offset, SEEK_SET);
#endif
        if (seek_result != 0) {
            fprintf(stderr, "failed to seek input tensor %s\n", name);
            return false;
        }

        if (quantize || ((qtype_used == GGML_TYPE_F16 || qtype_used == GGML_TYPE_F32) && qtype_used != type)) {
            if (quantize) {
                n_quantized++;
                printf("quantizing to %s... ", ggml_type_name(qtype_used));
            } else {
                printf("%s -> %s... ", ggml_type_name(type), ggml_type_name(qtype_used));
            }
            const int64_t nelements = ggml_nelements(t);
            const int64_t n_per_row = row_lens[i] > 0 ? row_lens[i] : t->ne[0];
            if (n_per_row <= 0 || nelements <= 0 || nelements % n_per_row != 0) {
                fprintf(stderr, "invalid tensor row layout for %s\n", name);
                return false;
            }
            // Keep complete rows, including flattened pointwise convolutions and
            // every expert in a 3-D bank. One unusually wide row is the minimum
            // working set; ordinary tensors use at most 1M F32 elements at once.
            const int64_t rows_per_chunk = std::max<int64_t>(1, (1 << 20) / n_per_row);
            const int64_t nrows = nelements / n_per_row;
            std::vector<uint8_t> source_data;
            const ggml_type_traits* traits = ggml_get_type_traits(type);
            if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && (!traits || !traits->to_float)) {
                fprintf(stderr, "no dequantizer for source type %s\n", ggml_type_name(type));
                return false;
            }

            const float* imatrix = nullptr;
            if (quantize && !g_imatrix.empty()) {
                auto it = g_imatrix.find(name);
                if (it != g_imatrix.end()) {
                    if ((int64_t)it->second.size() == n_per_row) {
                        imatrix = it->second.data();
                        printf("(imatrix) ");
                    } else {
                        printf("(imatrix shape %zu!=%lld, skipped) ", it->second.size(), (long long)n_per_row);
                    }
                }
            }

            size_t out_bytes = 0;
            for (int64_t row = 0; row < nrows; row += rows_per_chunk) {
                const int64_t rows = std::min(rows_per_chunk, nrows - row);
                const int64_t count = rows * n_per_row;
                f32_data.resize(count);
                if (type == GGML_TYPE_F32) {
                    if (fread(f32_data.data(), sizeof(float), count, fin) != (size_t)count) {
                        fprintf(stderr, "failed to read f32 data\n");
                        return false;
                    }
                } else {
                    const size_t src_bytes = ggml_row_size(type, n_per_row) * rows;
                    source_data.resize(src_bytes);
                    if (fread(source_data.data(), 1, src_bytes, fin) != src_bytes) {
                        fprintf(stderr, "failed to read %s data\n", ggml_type_name(type));
                        return false;
                    }
                    if (type == GGML_TYPE_F16) {
                        // memcpy avoids imposing alignment on a byte buffer.
                        for (int64_t j = 0; j < count; j++) {
                            ggml_fp16_t value;
                            memcpy(&value, source_data.data() + j * sizeof(value), sizeof(value));
                            f32_data[j] = ggml_fp16_to_fp32(value);
                        }
                    } else {
                        traits->to_float(source_data.data(), f32_data.data(), count);
                    }
                }
                const size_t chunk_bytes = ggml_row_size(qtype_used, n_per_row) * rows;
                q_data.resize(chunk_bytes);
                if (quantize) {
                    const size_t written =
                        quantize_rows(qtype_used, f32_data.data(), q_data.data(), rows, n_per_row, imatrix);
                    if (written != chunk_bytes) {
                        fprintf(stderr, "unexpected quantized chunk size for %s\n", name);
                        return false;
                    }
                } else if (qtype_used == GGML_TYPE_F16) {
                    for (int64_t j = 0; j < count; j++) {
                        const ggml_fp16_t value = ggml_fp32_to_fp16(f32_data[j]);
                        memcpy(q_data.data() + j * sizeof(value), &value, sizeof(value));
                    }
                } else {
                    memcpy(q_data.data(), f32_data.data(), chunk_bytes);
                }
                if (!write_output(q_data.data(), chunk_bytes, "write converted tensor to"))
                    return false;
                out_bytes += chunk_bytes;
            }
            // GGUF aligns tensors, never individual chunks.
            if (!write_padding(out_bytes))
                return false;
            printf("done\n");
        } else {
            printf("copying... ");
            q_data.resize(std::min<size_t>(size, 1 << 20));
            for (size_t remaining = size; remaining > 0;) {
                const size_t count = std::min(remaining, q_data.size());
                if (fread(q_data.data(), 1, count, fin) != count) {
                    fprintf(stderr, "failed to read raw data\n");
                    return false;
                }
                if (!write_output(q_data.data(), count, "write copied tensor to"))
                    return false;
                remaining -= count;
            }
            if (!write_padding(size))
                return false;
            printf("done\n");
        }
    }

    // Rewrite metadata header. Since tensor types were set correctly in
    // the first pass (before gguf_add_tensor), meta_size should be stable.
    if (fflush(fout) != 0)
        return output_error("flush tensor data to");
    if (fseek(fout, 0, SEEK_SET) != 0)
        return output_error("seek metadata in");
    gguf_get_meta_data(ctx_out, meta_data.data());
    if (!write_output(meta_data.data(), meta_size, "rewrite metadata in"))
        return false;
    if (fflush(fout) != 0)
        return output_error("flush metadata to");
    // A successful flush does not guarantee that close succeeds (e.g. network
    // storage). fclose consumes the stream even when it returns an error.
    if (fclose(output_file.release()) != 0)
        return output_error("close");

    printf("%s: quantized %d / %d tensors; %d tensor types changed; %d output tensors use quantized storage\n",
           __func__, n_quantized, n_tensors, n_type_changed, n_quantized_output);
    if (ggml_is_quantized(qtype) && n_quantized_output == 0) {
        fprintf(stderr,
                "%s: WARNING — no output tensors use quantized storage. Tensors were copied or converted "
                "to floating point; check weight selection, row widths and tensor-type overrides.\n",
                __func__);
    }

    printf("%s: metadata rewrite: %zu / %zu bytes at offset 0, magic=0x%08x\n", __func__, meta_size, meta_size,
           *(uint32_t*)meta_data.data());

    return true;
}

int main(int argc, char** argv) {
    // Collect positional args, allowing an optional --imatrix flag anywhere.
    std::vector<std::string> pos;
    std::string imatrix_path;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--imatrix") {
            if (i + 1 >= argc) {
                fprintf(stderr, "--imatrix requires a file path\n");
                return 1;
            }
            imatrix_path = argv[++i];
        } else if (a == "--threads" || a == "-t") {
            g_threads = i + 1 < argc ? atoi(argv[++i]) : 0;
            if (g_threads < 1) {
                fprintf(stderr, "%s requires a number of at least 1\n", a.c_str());
                return 1;
            }
        } else if (a == "--tensor-type") {
            if (i + 1 >= argc) {
                fprintf(stderr, "--tensor-type requires <regex>=<type>\n");
                return 1;
            }
            std::string rule = argv[++i];
            size_t eq = rule.rfind('=');
            if (eq == std::string::npos) {
                fprintf(stderr, "--tensor-type expects <regex>=<type>, got '%s'\n", rule.c_str());
                return 1;
            }
            std::string pat = rule.substr(0, eq), tn = rule.substr(eq + 1);
            ggml_type ot = crispasr_parse_type_name(tn);
            if (ot == GGML_TYPE_COUNT) {
                fprintf(stderr, "--tensor-type: unknown type '%s'\n", tn.c_str());
                return 1;
            }
            try {
                g_type_overrides.emplace_back(std::regex(pat), ot);
                g_type_override_src.push_back(rule);
            } catch (const std::regex_error& e) {
                fprintf(stderr, "--tensor-type: bad regex '%s': %s\n", pat.c_str(), e.what());
                return 1;
            }
        } else {
            pos.push_back(a);
        }
    }

    if (pos.size() != 3) {
        fprintf(stderr, "usage: %s model-f16.gguf model-quant.gguf type [--imatrix <file>]\n", argv[0]);
        fprintf(stderr, "             [--tensor-type <regex>=<type> ...] [--threads N]\n");
        fprintf(stderr, "  input may be F16/F32 OR an already-quantized (e.g. q8_0) GGUF — a\n");
        fprintf(stderr, "  quantized source is dequantized then re-quantized to the target.\n");
        fprintf(stderr, "  --imatrix <f>  use an importance-matrix GGUF to steer k-quant/IQ\n");
        fprintf(stderr, "                 precision (improves quality, esp. for iq4_* / low-bit).\n");
        fprintf(stderr, "  --tensor-type <regex>=<type>  per-tensor precision override (repeatable,\n");
        fprintf(stderr, "                 first match wins, overrides the built-in arch guards).\n");
        fprintf(stderr, "                 e.g. --tensor-type 'output\\.weight=q8_0' --tensor-type '\\.ffn=q6_k'\n");
        ggml_print_ftypes(stderr);
        return 1;
    }

    const std::string fname_inp = pos[0];
    const std::string fname_out = pos[1];
    const ggml_ftype ftype = ggml_parse_ftype(pos[2].c_str());

    if (!imatrix_path.empty()) {
        crispasr_load_imatrix(imatrix_path); // non-fatal: falls back to unweighted if empty
    }

    if (!crispasr_model_quantize(fname_inp, fname_out, ftype, !imatrix_path.empty())) {
        fprintf(stderr, "failed to quantize model\n");
        return 1;
    }

    return 0;
}
