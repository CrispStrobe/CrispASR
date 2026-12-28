// chatterbox_s3gen.cpp — S3Gen (flow matching) + HiFTGenerator vocoder.
//
// This file implements the second and third stages of the Chatterbox pipeline:
//   Stage 2: Speech tokens → mel-spectrogram via conditional flow matching
//   Stage 3: Mel → 24 kHz waveform via HiFT-GAN vocoder
//
// Architecture (from chatterbox/models/s3gen/):
//   - UpsampleConformerEncoder: 6 pre-upsample + 4 post-upsample conformer
//     blocks with relative positional self-attention (512D, 8 heads, 2048 FFN)
//   - ConditionalDecoder: UNet1D with causal conv1d, 1 down + 12 mid + 1 up
//     blocks, each containing CausalResnetBlock1D + 4 BasicTransformerBlocks
//   - CausalConditionalCFM: Euler ODE solver, 10 steps, cosine t-schedule
//   - HiFTGenerator: F0 prediction → SineGen → ConvTranspose1D chain → iSTFT
//
// Weight loading: reads from chatterbox-s3gen-f16.gguf produced by
// models/convert-chatterbox-to-gguf.py. All tensor names are prefixed
// with "s3." matching the converter's map_s3gen_name().

#include "chatterbox_campplus.h"
#include "chatterbox_s3gen.h"
#include "chatterbox_s3tok.h"
#include "core/chatterbox_f0_conv.h"
#include "core/chatterbox_hift_simdconv.h"
#include "core/cpu_mish.h"
#include "core/cpu_snake.h"
#include "core/hift_simdconv.h"
#include "core/sched_prof.h"
#include "core/conv.h"
#include "core/dac_decoder.h" // core_dac::fastconv_cache (shared FASTCONV)
#include "core/gguf_loader.h"
#include "core/gpu_backend_pref.h" // crispasr_init_gpu_backend (#214)
#include "core/crispasr_env.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "core/ggml_cpu_backend.h"

// ===========================================================================
// Bench instrumentation — `CB_S3GEN_BENCH=1` for per-stage timings.
// ===========================================================================

static bool cb_s3gen_bench_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = crispasr_env::get("CRISPASR_CB_S3GEN_BENCH");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

struct cb_s3gen_bench_stage {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit cb_s3gen_bench_stage(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~cb_s3gen_bench_stage() {
        if (!cb_s3gen_bench_enabled())
            return;
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::fprintf(stderr, "  cb_s3gen_bench: %-22s %.2f ms\n", name, ms);
    }
};

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Read tensor data into float buffer, dequantizing if needed.
static void tensor_get_f32(ggml_tensor* t, float* out, size_t offset_bytes, size_t n_elem) {
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out, offset_bytes, n_elem * sizeof(float));
    } else {
        size_t raw_bytes = ggml_nbytes(t);
        if (offset_bytes > 0) {
            // Partial read: dequantize entire tensor then copy the slice
            std::vector<char> raw(raw_bytes);
            ggml_backend_tensor_get(t, raw.data(), 0, raw_bytes);
            size_t total_elem = ggml_nelements(t);
            std::vector<float> all(total_elem);
            const auto* tt = ggml_get_type_traits(t->type);
            if (tt && tt->to_float) {
                tt->to_float(raw.data(), all.data(), (int64_t)total_elem);
            } else {
                std::memset(all.data(), 0, total_elem * sizeof(float));
            }
            size_t start_elem = offset_bytes / sizeof(float);
            std::memcpy(out, all.data() + start_elem, n_elem * sizeof(float));
        } else {
            std::vector<char> raw(raw_bytes);
            ggml_backend_tensor_get(t, raw.data(), 0, raw_bytes);
            const auto* tt = ggml_get_type_traits(t->type);
            if (tt && tt->to_float) {
                tt->to_float(raw.data(), out, (int64_t)n_elem);
            } else {
                std::memset(out, 0, n_elem * sizeof(float));
            }
        }
    }
}

static std::vector<float> hift_pcm_from_conv_post_impl(const float* stft_cf, int T_stft, int T_mel, bool full_idft) {
    const int istft_nfft = 16;
    const int istft_hop = 4;
    const int n_freq = istft_nfft / 2 + 1; // 9
    if (!stft_cf || T_stft <= 0 || T_mel <= 0) {
        return {};
    }

    const int n_samples = (T_stft - 1) * istft_hop + istft_nfft;
    std::vector<float> wav(n_samples, 0.0f);
    std::vector<float> win_sum(n_samples, 0.0f);

    std::vector<float> win(istft_nfft);
    for (int i = 0; i < istft_nfft; ++i) {
        win[i] = 0.5f * (1.0f - std::cos(2.0f * (float)M_PI * i / (float)istft_nfft));
    }
    float dft_cos[16][16], dft_sin[16][16]; // [bin][sample]
    for (int k = 0; k < istft_nfft; ++k) {
        for (int n = 0; n < istft_nfft; ++n) {
            const float angle = 2.0f * (float)M_PI * k * n / (float)istft_nfft;
            dft_cos[k][n] = std::cos(angle);
            dft_sin[k][n] = std::sin(angle);
        }
    }

    for (int frame = 0; frame < T_stft; ++frame) {
        float mag[9], ph[9];
        for (int f = 0; f < n_freq; ++f) {
            const float raw_mag = stft_cf[(size_t)f * T_stft + (size_t)frame];
            mag[f] = std::min(100.0f, std::exp(raw_mag));
            ph[f] = std::sin(stft_cf[(size_t)(n_freq + f) * T_stft + (size_t)frame]);
        }

        float re[9], im[9];
        for (int f = 0; f < n_freq; ++f) {
            re[f] = mag[f] * std::cos(ph[f]);
            im[f] = mag[f] * std::sin(ph[f]);
        }

        const int start = frame * istft_hop;
        if (full_idft) {
            float re_full[16] = {0.0f}, im_full[16] = {0.0f};
            for (int f = 0; f < n_freq; ++f) {
                re_full[f] = re[f];
                im_full[f] = im[f];
            }
            for (int f = 1; f < n_freq - 1; ++f) {
                re_full[istft_nfft - f] = re[f];
                im_full[istft_nfft - f] = -im[f];
            }
            for (int n = 0; n < istft_nfft && (start + n) < n_samples; ++n) {
                float sample = 0.0f;
                for (int k = 0; k < istft_nfft; ++k) {
                    sample += re_full[k] * dft_cos[k][n] - im_full[k] * dft_sin[k][n];
                }
                sample /= (float)istft_nfft;
                wav[start + n] += sample * win[n];
                win_sum[start + n] += win[n] * win[n];
            }
        } else {
            for (int n = 0; n < istft_nfft && (start + n) < n_samples; ++n) {
                float sample = re[0];
                for (int f = 1; f < n_freq - 1; ++f) {
                    sample += 2.0f * (re[f] * dft_cos[f][n] - im[f] * dft_sin[f][n]);
                }
                sample += re[n_freq - 1] * dft_cos[n_freq - 1][n] - im[n_freq - 1] * dft_sin[n_freq - 1][n];
                sample /= (float)istft_nfft;
                wav[start + n] += sample * win[n];
                win_sum[start + n] += win[n] * win[n];
            }
        }
    }

    for (int i = 0; i < n_samples; ++i) {
        if (win_sum[i] > 1e-8f) {
            wav[i] /= win_sum[i];
        }
    }

    const int center_pad = istft_nfft / 2;
    const int final_len = T_mel * 480;
    std::vector<float> wav_trimmed;
    wav_trimmed.reserve((size_t)final_len);
    for (int i = 0; i < final_len; ++i) {
        const int src = center_pad + i;
        const float v = (src >= 0 && src < (int)wav.size()) ? wav[src] : 0.0f;
        wav_trimmed.push_back(std::max(-0.99f, std::min(0.99f, v)));
    }

    return wav_trimmed;
}

// PyTorch-compatible MT19937 Gaussian fill. Matches the helper already used
// by VibeVoice so diffusion noise follows the same CPU torch.randn path.
namespace {
struct mt19937_state {
    uint32_t mt[624];
    int mti = 624;
};

static void mt19937_seed(mt19937_state& s, uint32_t seed) {
    s.mt[0] = seed;
    for (int i = 1; i < 624; i++) {
        s.mt[i] = 1812433253u * (s.mt[i - 1] ^ (s.mt[i - 1] >> 30)) + (uint32_t)i;
    }
    s.mti = 624;
}

static uint32_t mt19937_next(mt19937_state& s) {
    if (s.mti >= 624) {
        for (int i = 0; i < 624; i++) {
            uint32_t y = (s.mt[i] & 0x80000000u) | (s.mt[(i + 1) % 624] & 0x7FFFFFFFu);
            s.mt[i] = s.mt[(i + 397) % 624] ^ (y >> 1);
            if (y & 1) {
                s.mt[i] ^= 0x9908B0DFu;
            }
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

static inline float mt_uniform_torch_float(mt19937_state& rng) {
    return (float)(mt19937_next(rng) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}
} // namespace

static void torch_normal_fill_16(float* data) {
    for (int j = 0; j < 8; j++) {
        const float u1 = 1.0f - data[j];
        const float u2 = data[j + 8];
        const float radius = sqrtf(-2.0f * logf(u1));
        const float theta = 2.0f * (float)M_PI * u2;
        data[j] = radius * cosf(theta);
        data[j + 8] = radius * sinf(theta);
    }
}

static void fill_gaussian_noise(float* data, int n, mt19937_state& rng) {
    if (n <= 0) {
        return;
    }
    if (n < 16) {
        float tmp[16];
        for (int i = 0; i < 16; i++) {
            tmp[i] = mt_uniform_torch_float(rng);
        }
        torch_normal_fill_16(tmp);
        memcpy(data, tmp, (size_t)n * sizeof(float));
        return;
    }
    for (int i = 0; i < n; i++) {
        data[i] = mt_uniform_torch_float(rng);
    }
    int i = 0;
    for (; i <= n - 16; i += 16) {
        torch_normal_fill_16(data + i);
    }
    if (i < n) {
        float* tail = data + n - 16;
        for (int j = 0; j < 16; j++) {
            tail[j] = mt_uniform_torch_float(rng);
        }
        torch_normal_fill_16(tail);
    }
}

struct chatterbox_hift_simd_resblock {
    core_chatterbox_hift_simdconv::PackedConv c1[3];
    core_chatterbox_hift_simdconv::PackedConv c2[3];
};

// ── Context ──────────────────────────────────────────────────────

struct chatterbox_s3gen_context {
    int n_threads = 4;
    int verbosity = 1;
    bool istft_full_idft = false; // CRISPASR_HIFT_FULL_IDFT=1 → torch.istft-compatible path
    // When true, UNet mul_mat compute nodes are automatically routed to CPU to
    // prevent compound FP16 rounding through the 10-step CFM Euler solver.
    // Bisected cross-backend: Metal (round 7) + CUDA P100 (round 8, 2026-05-23).
    // GPU mul_mat kernels accumulate in F16 even for F32-type inputs (Metal
    // simdgroup tiles, CUDA wmma fragments); CPU mul_mat uses genuine F32 dequant
    // + F32 accumulation and fully restores s3gen_mel cos_min from 0.858→1.000.
    //
    // NOT auto-enabled: the ggml GPU-backed scheduler + CPU-pinned compute
    // produces NaN in full-pipeline runs at large T_mel (≥392) due to Metal/CUDA
    // synchronization issues with GPU→CPU tensor copies. The fix is mathematically
    // correct (diff harness cos_min=1.000 at T=102) but not yet safe for production.
    // Use CRISPASR_S3GEN_UNET_PIN_CPU_OP=mul_mat to opt in for testing.
    bool unet_pin_mm_cpu = false;

    // True when the UNet weights are GPU-resident (default since we switched to
    // full GPU + GGML_PREC_F32 mul_mat hints; opt-out via CRISPASR_S3GEN_UNET_CPU=1).
    bool unet_on_gpu = false;

    // Set at load time on Metal when the CFM (s3.fd.*) weights are quantized.
    // Metal's q8_0 mat-vec kernel (kernel_quantize_q8_0_f32 +
    // kernel_mul_mv_q8_0_q8_0) requantizes the F32 activations to q8_0 and does
    // q8×q8, ignoring the GGML_PREC_F32 hint mul_mat_hp() sets — corrupting the
    // CFM (NaN on the batch=2 fused CFG graph at the very first Euler step;
    // finite-but-garbage on the batch=1 path). It is NOT a 10-step accumulation.
    // CPU dequantizes q8→F32 and computes F32×F32 (correct), so routing the CFM
    // to CPU restores intelligible mel; F16 s3gen stays GPU-resident (it takes
    // the correct mul_mm_f16_f32_hp path). CUDA is unaffected (PLAN #83 validated
    // GPU+PREC_F32 to cos 1.0 on P100), so this is gated to Metal builds. Opt
    // back onto GPU with CRISPASR_S3GEN_UNET_CPU=0. (A GPU-keeping alternative
    // would be to dequantize s3.fd.* to F16 at load on Metal.)
    bool force_unet_cpu = false;


    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_context* ctx_w = nullptr;
    ggml_backend_buffer_t buf_w = nullptr;
    // PLAN #83 r9: when backend != backend_cpu, UNet weights (s3.fd.*) are
    // loaded into a separate CPU buffer so the ggml scheduler auto-routes
    // the 396 mul_mat calls in the CFM denoiser to CPU. Avoids the GPU FP16
    // accumulator drift that compounds 1000× through 10 Euler steps.
    ggml_backend_buffer_t buf_cpu_w = nullptr;
    std::map<std::string, ggml_tensor*> tensors;

    ggml_backend_sched_t sched = nullptr;
    std::vector<uint8_t> compute_meta;

    // §208 — alternative single-all-GPU raw-gallocr CFM path
    // (CRISPASR_S3GEN_UNET_GALLOCR=1). The legacy `sched` path rebuilds +
    // re-allocates the b2 UNet graph every Euler step (~54% of synthesis) and
    // cannot cache (sched mutates the graph on alloc — SIGSEGV on reuse). A raw
    // ggml_gallocr on a single GPU backend does NOT mutate the graph on alloc,
    // so the b2 graph + allocation are built once per T_mel and reused across all
    // Euler steps (set 3 inputs → ggml_backend_graph_compute → read output).
    // Independent of `sched`/`compute_meta` so the encoder/vocoder are untouched.
    // §208 verdict: correct (parity 0.999) but a perf DUD — the host build+alloc
    // it eliminates is only ~0.3% of the compute-bound per-step. Default OFF.
    bool unet_gallocr_active = false;
    ggml_gallocr_t unet_galloc = nullptr;
    ggml_context* unet_cached_ctx = nullptr; // owns the cached b2 graph (kept alive)
    ggml_cgraph* unet_cached_gf = nullptr;
    int unet_cached_T = 0;
    std::vector<uint8_t> unet_cache_meta; // persistent meta buffer for the cached graph

    // Pre-permuted ConvTranspose1d weights for decomposed mul_mat + col2im_1d.
    static constexpr int kMaxUps = 4;
    ggml_tensor* ups_w_perm[kMaxUps] = {};
    ggml_context* ctx_perm = nullptr;
    ggml_backend_buffer_t buf_perm = nullptr;

    // F16-dequantized CFM (s3.fd.*) weights, used on Metal when the GGUF is
    // quantized: Metal's q8 mat-vec kernel requantizes activations to q8 and
    // corrupts the flow-matcher, so we dequantize the CFM weights to F16 at
    // load and keep them GPU-resident (correct mul_mm_f16_f32_hp path). See
    // force_unet_cpu comment for the full diagnosis.
    bool dequant_cfm_f16 = false;
    ggml_context* ctx_f16 = nullptr;
    ggml_backend_buffer_t buf_f16 = nullptr;

    // FASTCONV (docs/perf-sweep/PLAN.md): baked F32 copies of the F16 conv
    // kernels, so the fork's per-graph F16→F32 cast (in ggml_conv_1d) becomes a
    // no-op. Two caches because s3gen weights are split across backends (split
    // load routes s3.fd.*→CPU, rest→GPU; the Metal CFM fix moves quantized
    // s3.fd.* back to GPU) — each F16 conv kernel is baked on ITS OWN backend so
    // the pointer-swap in c->tensors preserves placement exactly. Cast-kill only
    // (no k=1→matmul), which is bitwise-identical to the legacy cast. Gated
    // CRISPASR_S3GEN_FASTCONV (default OFF pending a full seeded A/B on a quiet box).
    core_dac::fastconv_cache fc_gpu;
    core_dac::fastconv_cache fc_cpu;

    // CPU HiFT ResBlock fast path: 9 main + 3 source ResBlocks, 6 Conv1d
    // kernels each. The weights are packed once at load; graph execution keeps
    // each ResBlock in a time-major [T][C] byte layout between its convolutions.
    bool hift_simdconv_enabled = false;
    chatterbox_hift_simd_resblock hift_main_simd[9];
    chatterbox_hift_simd_resblock hift_source_simd[3];

    mt19937_state noise_rng{};
    uint32_t noise_seed = 0;

    // Per-call performance counters (populated when CHATTERBOX_BENCH=1)
    struct {
        int64_t t_encoder_us = 0;
        int64_t t_cfm_us = 0;
        int64_t t_vocoder_us = 0;
        int n_cfm_steps = 0;
        int T_mel = 0;
    } last_perf;

    // S3Tokenizer (module 3 of native voice clone). Bound from the s3.tok.*
    // tensors after weight load. See chatterbox_s3tok.{h,cpp}.
    cb_s3tok_model s3tok;

    // CAMPPlus speaker encoder (module 4). Bound from the s3.se.* tensors;
    // the forward runs on CPU (no ggml graph). See chatterbox_campplus.{h,cpp}.
    cb_campplus_model campplus;
    chatterbox_campplus::cb_campplus_runtime campplus_cache;
    // Placeholder field referenced from the bind block as a syntactic anchor —
    // unused at runtime. Kept here so the bind block compiles cleanly without
    // adding a fragile pre-declaration. (`(void)` shuts up -Wunused-variable.)
    int s3tok_campplus_unused = 0;

    ~chatterbox_s3gen_context() {
        if (unet_galloc)
            ggml_gallocr_free(unet_galloc);
        if (unet_cached_ctx)
            ggml_free(unet_cached_ctx);
        if (sched)
            ggml_backend_sched_free(sched);
        if (buf_perm)
            ggml_backend_buffer_free(buf_perm);
        if (ctx_perm)
            ggml_free(ctx_perm);
        if (buf_f16)
            ggml_backend_buffer_free(buf_f16);
        if (ctx_f16)
            ggml_free(ctx_f16);
        fc_gpu.free();
        fc_cpu.free();
        if (ctx_w)
            ggml_free(ctx_w);
        if (buf_w)
            core_gguf::release_weight_buffer(buf_w);
        if (buf_cpu_w)
            core_gguf::release_weight_buffer(buf_cpu_w);
        if (backend && backend != backend_cpu)
            ggml_backend_free(backend);
        if (backend_cpu)
            ggml_backend_free(backend_cpu);
    }
};

// ── Per-sub-graph CPU-override helper ────────────────────────────
//
// Diagnostic env knobs to localize which S3Gen sub-graph breaks on GPU:
//   CRISPASR_S3GEN_ENCODER_CPU=1   — Conformer encoder
//   CRISPASR_S3GEN_UNET_CPU=1      — UNet1D CFM denoiser
//   CRISPASR_S3GEN_VOCODER_CPU=1   — HiFT vocoder
//
// Implementation strategy: ggml_backend_sched requires the CPU backend
// to be LAST in the backend list, so we can't swap to a "CPU-only"
// scheduler. Instead, we keep using c->sched ([GPU, CPU]) and, when the
// env knob is set, walk every compute node in the built graph and pin
// it to the CPU backend via ggml_backend_sched_set_tensor_backend. The
// scheduler then routes those compute ops to CPU; only the GPU-resident
// weight tensors stay on GPU and get copied over as needed.
enum class s3gen_subgraph { encoder, unet, vocoder };
// True when the CFM denoiser weights (s3.fd.*) in the GGUF are quantized.
// Peeks tensor types from the metadata without loading the weights, so the
// residency decision can be made before the (split) load.
static bool s3gen_cfm_is_quantized(const char* path) {
    gguf_context* meta = core_gguf::open_metadata(path);
    if (!meta)
        return false;
    bool quantized = false;
    const int64_t n = gguf_get_n_tensors(meta);
    for (int64_t i = 0; i < n; i++) {
        const char* name = gguf_get_tensor_name(meta, i);
        if (name && std::strncmp(name, "s3.fd.", 6) == 0 && ggml_is_quantized(gguf_get_tensor_type(meta, i))) {
            quantized = true;
            break;
        }
    }
    core_gguf::free_metadata(meta);
    return quantized;
}

static bool s3gen_env_force_cpu(s3gen_subgraph which) {
    const char* envname = nullptr;
    switch (which) {
    case s3gen_subgraph::encoder:
        envname = "CRISPASR_S3GEN_ENCODER_CPU";
        break;
    case s3gen_subgraph::unet:
        envname = "CRISPASR_S3GEN_UNET_CPU";
        break;
    case s3gen_subgraph::vocoder:
        envname = "CRISPASR_S3GEN_VOCODER_CPU";
        break;
    }
    const char* env = envname ? std::getenv(envname) : nullptr;
    return env && (env[0] == '1' || env[0] == 'y' || env[0] == 'Y');
}
// Per-op-type "keep on GPU" filter for the UNet1D bisect (PLAN #83 r7).
// When CRISPASR_S3GEN_UNET_KEEP_GPU_OP=<name> is set, the pin function still
// pins everything to CPU EXCEPT the named op type. Pin is forced ON when the
// keep-op env is set so the bisect works without also setting UNET_CPU=1.
// Accepted names: ggml_op_name() lowercase ("conv_1d", "mul_mat", "norm",
// "add", "flash_attn_ext", "concat", "scale", "view", "cont", "reshape",
// "transpose", "permute") OR ggml_unary_op_name() lowercase with a "unary_"
// prefix ("unary_mish", "unary_gelu", "unary_tanh", "unary_softplus",
// "unary_exp", "unary_log", "unary_silu").
static bool s3gen_match_keep_op(const ggml_tensor* node, const char* keep) {
    if (!keep || !*keep)
        return false;
    auto eq_icase = [](const char* a, const char* b) {
        if (!a || !b)
            return false;
        while (*a && *b) {
            char ca = (char)std::tolower((unsigned char)*a++);
            char cb = (char)std::tolower((unsigned char)*b++);
            if (ca != cb)
                return false;
        }
        return *a == 0 && *b == 0;
    };
    const char* opname = ggml_op_name(node->op);
    // ggml_op_name returns "OP_<UPPER>" — strip the "OP_" prefix for the match.
    if (opname && std::strncmp(opname, "OP_", 3) == 0)
        opname += 3;
    if (eq_icase(opname, keep))
        return true;
    if (node->op == GGML_OP_UNARY) {
        const char* uname = ggml_unary_op_name(ggml_get_unary_op(node));
        if (uname && std::strncmp(uname, "UNARY_OP_", 9) == 0)
            uname += 9;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "unary_%s", uname ? uname : "");
        if (eq_icase(buf, keep))
            return true;
        if (eq_icase(uname, keep))
            return true;
    }
    return false;
}

static void s3gen_maybe_pin_graph_to_cpu(chatterbox_s3gen_context* c, ggml_cgraph* gf, s3gen_subgraph which) {
    if (c->backend == c->backend_cpu)
        return; // already on CPU — no-op

    const bool is_unet = (which == s3gen_subgraph::unet);
    const char* keep_env = is_unet ? std::getenv("CRISPASR_S3GEN_UNET_KEEP_GPU_OP") : nullptr;
    const char* pin_only_env = is_unet ? std::getenv("CRISPASR_S3GEN_UNET_PIN_CPU_OP") : nullptr;
    const bool keep_mode = keep_env && *keep_env;
    const bool pin_only_mode = pin_only_env && *pin_only_env;

    // Auto-pin mul_mat to CPU for the UNet when on GPU unless the user has
    // explicitly opted into a KEEP_GPU or PIN_CPU env override, or force-CPU is set.
    // GPU mul_mat kernels (Metal simdgroup tiles, CUDA wmma fragments) accumulate
    // in F16 and introduce ~1e-4 per-element drift that compounds 1000x through
    // the 10-step CFM Euler solver → cos_min 0.858 on both M1 and CUDA P100.
    // CPU mul_mat uses genuine F32 dequant + F32 accumulation and restores
    // cos_min = 1.000 (bisected rounds 7 + 8, 2026-05-23).
    // Override: set CRISPASR_S3GEN_UNET_PIN_CPU_OP, CRISPASR_S3GEN_UNET_KEEP_GPU_OP,
    // or CRISPASR_S3GEN_UNET_CPU=1 to take manual control.
    // force_cpu takes full priority — auto_pin_mm does not apply when UNET_CPU=1.
    const bool force_cpu = s3gen_env_force_cpu(which) || (is_unet && c->force_unet_cpu);
    const bool auto_pin_mm = is_unet && c->unet_pin_mm_cpu && !keep_mode && !pin_only_mode && !force_cpu;

    if (!force_cpu && !keep_mode && !pin_only_mode && !auto_pin_mm)
        return;

    if (c->verbosity >= 1) {
        const char* tag = which == s3gen_subgraph::encoder ? "ENCODER"
                          : which == s3gen_subgraph::unet  ? "UNET"
                                                           : "VOCODER";
        static int log_seen[3] = {0, 0, 0};
        int idx = which == s3gen_subgraph::encoder ? 0 : which == s3gen_subgraph::unet ? 1 : 2;
        if (!log_seen[idx]) {
            if (auto_pin_mm) {
                fprintf(stderr,
                        "s3gen: [%s] auto-pinning mul_mat to CPU (GPU FP16 compound drift fix; "
                        "override with CRISPASR_S3GEN_UNET_PIN_CPU_OP or CRISPASR_S3GEN_UNET_KEEP_GPU_OP)\n",
                        tag);
            } else if (keep_mode) {
                fprintf(stderr, "s3gen: [%s] keeping op type \"%s\" on GPU; pinning all other compute nodes to CPU\n",
                        tag, keep_env);
            } else {
                fprintf(stderr, "s3gen: CRISPASR_S3GEN_%s_CPU=1 — pinning all compute nodes to CPU backend\n", tag);
            }
            log_seen[idx] = 1;
        }
    }

    const int n_nodes = ggml_graph_n_nodes(gf);
    int n_pinned = 0;
    int n_kept_gpu = 0;
    for (int i = 0; i < n_nodes; i++) {
        ggml_tensor* node = ggml_graph_node(gf, i);
        if (!node)
            continue;
        if (node->op == GGML_OP_NONE)
            continue;
        if (auto_pin_mm) {
            if (node->op == GGML_OP_MUL_MAT) {
                ggml_backend_sched_set_tensor_backend(c->sched, node, c->backend_cpu);
                n_pinned++;
            } else {
                n_kept_gpu++;
            }
            continue;
        }
        if (pin_only_mode) {
            // Inverse bisect: pin only the named op type to CPU; leave
            // everything else on GPU (default backend). Identifies the
            // op whose Metal vs CPU divergence is responsible.
            if (s3gen_match_keep_op(node, pin_only_env)) {
                ggml_backend_sched_set_tensor_backend(c->sched, node, c->backend_cpu);
                n_pinned++;
            } else {
                n_kept_gpu++;
            }
            continue;
        }
        if (keep_mode && s3gen_match_keep_op(node, keep_env)) {
            n_kept_gpu++;
            continue;
        }
        ggml_backend_sched_set_tensor_backend(c->sched, node, c->backend_cpu);
        n_pinned++;
    }
    if (c->verbosity >= 1) {
        const char* tag = which == s3gen_subgraph::encoder ? "ENCODER"
                          : which == s3gen_subgraph::unet  ? "UNET"
                                                           : "VOCODER";
        static int logged_count[3] = {0, 0, 0};
        int idx = which == s3gen_subgraph::encoder ? 0 : which == s3gen_subgraph::unet ? 1 : 2;
        if (logged_count[idx] < 1) {
            if (auto_pin_mm) {
                fprintf(stderr, "s3gen: [%s] pinned %d mul_mat nodes to CPU, %d other nodes on GPU\n", tag, n_pinned,
                        n_kept_gpu);
            } else if (keep_mode) {
                fprintf(stderr, "s3gen: [%s] pinned %d nodes to CPU, kept %d nodes on GPU (filter \"%s\")\n", tag,
                        n_pinned, n_kept_gpu, keep_env);
            } else {
                fprintf(stderr, "s3gen: [%s] pinned %d/%d compute nodes to CPU\n", tag, n_pinned, n_nodes);
            }
            logged_count[idx]++;
        }
    }
}

// ── Tensor lookup helper ─────────────────────────────────────────

static ggml_tensor* T(chatterbox_s3gen_context* c, const char* name) {
    return core_gguf::try_get(c->tensors, name);
}

static ggml_tensor* TR(chatterbox_s3gen_context* c, const char* name) {
    return core_gguf::require(c->tensors, name, "s3gen");
}

// ── Public API ──────────────────────────────────────────────────

extern "C" struct chatterbox_s3gen_context* chatterbox_s3gen_init_from_file(const char* path, int n_threads,
                                                                            int verbosity, bool use_gpu) {
    auto* c = new chatterbox_s3gen_context();
    c->n_threads = n_threads > 0 ? n_threads : 4;
    c->verbosity = verbosity;
    {
        const char* env = std::getenv("CRISPASR_HIFT_FULL_IDFT");
        c->istft_full_idft = env && (env[0] == '1' || env[0] == 'y' || env[0] == 'Y');
    }
    {
        const char* env = std::getenv("CRISPASR_CHATTERBOX_SEED");
        if (env && env[0]) {
            c->noise_seed = (uint32_t)strtoul(env, nullptr, 10);
        } else {
            c->noise_seed = (uint32_t)std::random_device{}();
        }
        mt19937_seed(c->noise_rng, c->noise_seed);
    }

    // Backend
    c->backend_cpu = core_cpu_backend::init();
    if (!c->backend_cpu) {
        fprintf(stderr, "s3gen: failed to init CPU backend\n");
        delete c;
        return nullptr;
    }
    // §212: apply the CPU thread count to the s3gen backend. Previously the
    // count was stored but never set on the backend, so the encoder / CFM (CPU
    // route) / HiFT vocoder all ran at ggml's default thread count regardless
    // of -t or CRISPASR_CHATTERBOX_THREADS. Honour the env directly too, so a
    // standalone s3gen (no parent chatterbox to pre-resolve it) is configurable.
    {
        int s3_threads = c->n_threads;
        if (const char* e = std::getenv("CRISPASR_CHATTERBOX_THREADS"); e && *e)
            s3_threads = std::max(1, atoi(e));
        c->n_threads = s3_threads;
        core_cpu_backend::set_n_threads(c->backend_cpu, s3_threads);
        if (verbosity >= 1)
            fprintf(stderr, "s3gen: CPU backend threads=%d\n", s3_threads);
    }
    c->backend = use_gpu ? crispasr_init_gpu_backend(c->n_threads) : c->backend_cpu;
    if (!c->backend) {
        if (verbosity >= 1 && use_gpu) {
            fprintf(stderr, "s3gen: GPU backend unavailable, falling back to CPU\n");
        }
    }
    c->backend = core_cpu_backend::gpu_or_cpu(c->backend, c->backend_cpu);
    // unet_pin_mm_cpu intentionally left false: partial GPU→CPU pinning causes
    // NaN via ggml scheduler sync issues at large T_mel. See unet_pin_mm_cpu comment.

    // Load weights — issue #94: print before the load too, since the
    // 366 MB chatterbox-turbo s3gen-q8_0 file can take 10-30 s on slow
    // disks and the silent gap reads as a hang.
    if (verbosity >= 1) {
        fprintf(stderr, "s3gen: loading from %s\n", path);
        std::fflush(stderr);
    }
    core_gguf::WeightLoad wl;
    bool loaded = false;
    // UNet GPU-residency: default ON when GPU is available.
    // GGML_PREC_F32 hints on all UNet mul_mat ops (mul_mat_hp()) give Metal
    // the _hp kernel path (F32 accumulation), fixing the FP16 compound drift
    // that caused cos_min 0.858 in PLAN #83 (see LEARNINGS Rounds 7 + 8).
    // The parallel=true sched (set below) handles CFG uncond divergence (Bug B).
    // Opt-out: CRISPASR_S3GEN_UNET_CPU=1 reverts to CPU residency for debugging.
    {
        const char* unet_cpu_env = std::getenv("CRISPASR_S3GEN_UNET_CPU");
        // Explicit env wins both ways: =1/y forces CPU, =0/n forces GPU (lets a
        // user override the Metal-q8 auto-route below).
        const bool unet_cpu_env_on =
            unet_cpu_env && (unet_cpu_env[0] == '1' || unet_cpu_env[0] == 'y' || unet_cpu_env[0] == 'Y');
        const bool unet_cpu_env_off =
            unet_cpu_env && (unet_cpu_env[0] == '0' || unet_cpu_env[0] == 'n' || unet_cpu_env[0] == 'N');
#ifdef GGML_USE_METAL
        // Metal q8 fix: Metal's q8 mat-vec kernel (kernel_quantize_q8_0_f32 +
        // kernel_mul_mv_q8_0_q8_0) requantizes the CFM activations to q8 and
        // corrupts the flow-matcher (NaN on the batch=2 CFG graph, garbage on
        // batch=1). Default fix: dequantize the quantized CFM (s3.fd.*) weights
        // to F16 at load and keep the CFM GPU-resident — the correct
        // mul_mm_f16_f32_hp path, at full GPU speed (the post-load conversion
        // below sets dequant_cfm_f16 results). CRISPASR_S3GEN_UNET_CPU=1 forces
        // the slower CPU route instead; CRISPASR_S3GEN_UNET_CPU=0 keeps the
        // (broken) q8 GPU path for debugging.
        if (!unet_cpu_env_on && !unet_cpu_env_off && c->backend != c->backend_cpu && s3gen_cfm_is_quantized(path)) {
            c->dequant_cfm_f16 = true;
        }
#endif
        const bool unet_cpu_forced = unet_cpu_env_on || c->force_unet_cpu;
        c->unet_on_gpu = (c->backend != c->backend_cpu) && !unet_cpu_forced;
        if (c->backend != c->backend_cpu && unet_cpu_forced) {
            // Hybrid: UNet weights on CPU, rest on GPU (opt-out path).
            auto is_gpu = [](const char* name, void*) -> bool { return std::strncmp(name, "s3.fd.", 6) != 0; };
            loaded = core_gguf::load_weights_split(path, c->backend, c->backend_cpu, is_gpu, nullptr, "s3gen", wl);
        } else {
            if (c->backend != c->backend_cpu && verbosity >= 1) {
                fprintf(stderr, "s3gen: UNet GPU-resident (GGML_PREC_F32 mul_mat); "
                                "set CRISPASR_S3GEN_UNET_CPU=1 to revert\n");
            }
            // Packed for the CPU: the matrices of the speech tokenizer, the encoder and the flow, which only matrix
            // products read. (Their convolutions are F16 or F32 with three dimensions and stay as they are.)
            const auto is_matrix = [](const char* name, void*) {
                for (const char* prefix : {"s3.tok.enc.", "s3.fe.", "s3.fd."})
                    if (std::strncmp(name, prefix, std::strlen(prefix)) == 0)
                        return std::strstr(name, ".attn") || std::strstr(name, ".mlp.") || std::strstr(name, ".ff.") ||
                               std::strstr(name, ".sa.l");
                return false;
            };
            loaded = core_gguf::load_weights_repack(path, c->backend, is_matrix, nullptr, "s3gen", wl, nullptr,
                                                    /*prefer_amx=*/true);
        }
    }
    if (!loaded) {
        delete c;
        return nullptr;
    }
    c->ctx_w = wl.ctx;
    c->buf_w = wl.buf;
    c->buf_cpu_w = wl.buf_cpu;
    c->tensors = std::move(wl.tensors);

    // Metal q8 fix (see dequant_cfm_f16 comment): replace each quantized CFM
    // (s3.fd.*) weight with an F16 GPU copy so the CFM uses the correct
    // mul_mm_f16_f32_hp Metal kernel instead of the activation-requantizing
    // q8 mat-vec kernel. CPU-side dequant (q8→F32→F16) is exact w.r.t. the
    // stored q8; the original q8 tensors stay in buf_w but are unreferenced.
    if (c->dequant_cfm_f16) {
        std::vector<ggml_tensor*> qsrc;
        for (auto& kv : c->tensors) {
            if (kv.first.rfind("s3.fd.", 0) == 0 && kv.second && ggml_is_quantized(kv.second->type))
                qsrc.push_back(kv.second);
        }
        if (!qsrc.empty()) {
            const size_t meta = ggml_tensor_overhead() * (qsrc.size() + 8) + 4096;
            struct ggml_init_params fp = {meta, nullptr, true};
            c->ctx_f16 = ggml_init(fp);
            std::vector<ggml_tensor*> f16dst(qsrc.size(), nullptr);
            for (size_t i = 0; i < qsrc.size(); i++) {
                ggml_tensor* s = qsrc[i];
                f16dst[i] = ggml_new_tensor(c->ctx_f16, GGML_TYPE_F16, ggml_n_dims(s), s->ne);
                if (f16dst[i])
                    ggml_set_name(f16dst[i], ggml_get_name(s));
            }
            c->buf_f16 = ggml_backend_alloc_ctx_tensors(c->ctx_f16, c->backend);
            size_t n_conv = 0, bytes_q = 0, bytes_f16 = 0;
            std::vector<char> raw;
            std::vector<float> f32;
            std::vector<ggml_fp16_t> f16;
            for (size_t i = 0; i < qsrc.size(); i++) {
                ggml_tensor* s = qsrc[i];
                ggml_tensor* d = f16dst[i];
                const auto* tt = ggml_get_type_traits(s->type);
                if (!d || !tt || !tt->to_float)
                    continue;
                const int64_t n = ggml_nelements(s);
                raw.resize(ggml_nbytes(s));
                ggml_backend_tensor_get(s, raw.data(), 0, ggml_nbytes(s));
                f32.resize((size_t)n);
                tt->to_float(raw.data(), f32.data(), n);
                f16.resize((size_t)n);
                ggml_fp32_to_fp16_row(f32.data(), f16.data(), n);
                ggml_backend_tensor_set(d, f16.data(), 0, (size_t)n * sizeof(ggml_fp16_t));
                c->tensors[ggml_get_name(s)] = d; // redirect graph lookups to the F16 copy
                n_conv++;
                bytes_q += ggml_nbytes(s);
                bytes_f16 += ggml_nbytes(d);
            }
            if (verbosity >= 1) {
                fprintf(stderr,
                        "s3gen: quantized CFM on Metal → dequantized %zu UNet1D weights q8→F16 GPU-resident "
                        "(%.0f→%.0f MiB; correct mul_mm_f16_f32_hp path, full GPU speed; "
                        "CRISPASR_S3GEN_UNET_CPU=1 for the CPU route)\n",
                        n_conv, bytes_q / 1048576.0, bytes_f16 / 1048576.0);
            }
        }
    }

    // SIMDCONV: pack the 72 HiFT ResBlock Conv1d kernels once at model load.
    // Shared core_hift_simdconv handles validation, tensor dequantization and
    // rollback; this model adapter contributes only tensor names + symmetric padding.
    {
        const char* e = std::getenv("CRISPASR_S3GEN_SIMDCONV");
        // On by default where it was measured to be faster than ggml: AVX2 and AVX-512.
        const auto isa = core_chatterbox_hift_simdconv::best_isa();
        const bool requested = e && *e ? e[0] != '0'
                                       : isa == core_chatterbox_hift_simdconv::Isa::avx512f ||
                                             isa == core_chatterbox_hift_simdconv::Isa::avx2;
        // is_cpu(), not `backend == backend_cpu`: a context can hold a separate
        // CPU backend instance for compute, and the pointer compare then reads
        // "GPU" under --no-gpu (the parakeet pick_backend lesson) — which would
        // silently keep SIMDCONV off on the exact machines it exists for.
        const bool cpu_vocoder = core_cpu_backend::is_cpu(c->backend) || s3gen_env_force_cpu(s3gen_subgraph::vocoder);
        core_hift_simdconv::Packer pack(requested && cpu_vocoder);

        const int dilations[3] = {1, 3, 5};
        char wn[64], bn[64];
        for (int rb = 0; rb < 9; ++rb) {
            for (int d = 0; d < 3; ++d) {
                std::snprintf(wn, sizeof(wn), "s3.v.rb.%d.c1.%d.weight", rb, d);
                std::snprintf(bn, sizeof(bn), "s3.v.rb.%d.c1.%d.bias", rb, d);
                pack.add(c->hift_main_simd[rb].c1[d], T(c, wn), T(c, bn), dilations[d]);
                std::snprintf(wn, sizeof(wn), "s3.v.rb.%d.c2.%d.weight", rb, d);
                std::snprintf(bn, sizeof(bn), "s3.v.rb.%d.c2.%d.bias", rb, d);
                pack.add(c->hift_main_simd[rb].c2[d], T(c, wn), T(c, bn), 1);
            }
        }
        for (int stage = 0; stage < 3; ++stage) {
            for (int d = 0; d < 3; ++d) {
                std::snprintf(wn, sizeof(wn), "s3.v.srb.%d.c1.%d.weight", stage, d);
                std::snprintf(bn, sizeof(bn), "s3.v.srb.%d.c1.%d.bias", stage, d);
                pack.add(c->hift_source_simd[stage].c1[d], T(c, wn), T(c, bn), dilations[d]);
                std::snprintf(wn, sizeof(wn), "s3.v.srb.%d.c2.%d.weight", stage, d);
                std::snprintf(bn, sizeof(bn), "s3.v.srb.%d.c2.%d.bias", stage, d);
                pack.add(c->hift_source_simd[stage].c2[d], T(c, wn), T(c, bn), 1);
            }
        }

        const int expected = 72;
        c->hift_simdconv_enabled = pack.finish(expected);
        const int packed = pack.count();
        if (std::getenv("CRISPASR_S3GEN_SIMDCONV_DEBUG") || (e && *e && requested && verbosity >= 1)) {
            const char* isa_used = c->hift_simdconv_enabled
                                       ? core_chatterbox_hift_simdconv::isa_name(c->hift_main_simd[0].c1[0].isa)
                                       : "fallback";
            fprintf(stderr, "s3gen: HiFT SIMDCONV %s: packed %d/%d ResBlock convs, isa=%s%s\n",
                    c->hift_simdconv_enabled ? "ON" : "OFF", packed, expected, isa_used,
                    requested && !cpu_vocoder ? " (GPU vocoder -> ggml fallback)" : "");
        }
    }

    // FASTCONV: bake F32 copies of the F16 conv kernels and redirect graph
    // lookups to them (same pointer-swap idiom as the ctx_f16 fix above), so
    // ggml_conv_1d skips its per-graph F16→F32 kernel cast. Bitwise-identical to
    // the legacy cast (the bake IS that conversion, done once at load). Each
    // kernel is baked on its OWN backend to preserve split-load placement.
    // Gated CRISPASR_S3GEN_FASTCONV; default OFF until a full seeded A/B lands.
    {
        // Default ON: the A/B proved cast-kill is audio byte-identical to the
        // legacy in-graph cast (ON vs OFF @seed42 = 0/32768 across all samples,
        // which for this flow-matching+AR pipeline also subsumes the determinism
        // gate — a non-deterministic run would have diverged). Set =0 to revert.
        const char* e = std::getenv("CRISPASR_S3GEN_FASTCONV");
        const bool on = !e || (e[0] != '0');
        if (on) {
            const bool have_gpu = (c->backend_cpu && c->backend_cpu != c->backend);
            ggml_backend_buffer_type_t cpu_buft =
                have_gpu ? ggml_backend_get_default_buffer_type(c->backend_cpu) : nullptr;
            std::vector<ggml_tensor*> gpu_k, cpu_k;
            for (auto& kv : c->tensors) {
                ggml_tensor* w = kv.second;
                if (!w || w->type != GGML_TYPE_F16 || ggml_n_dims(w) != 3)
                    continue; // conv kernels are the only 3D weights (matmuls are 2D)
                // SIMDCONV owns model-lifetime F32 packs for these 72 kernels;
                // avoid retaining a redundant FASTCONV F32 copy as well.
                const bool simd_resblock =
                    (kv.first.rfind("s3.v.rb.", 0) == 0 || kv.first.rfind("s3.v.srb.", 0) == 0) &&
                    (kv.first.find(".c1.") != std::string::npos || kv.first.find(".c2.") != std::string::npos);
                if (c->hift_simdconv_enabled && simd_resblock)
                    continue;
                // Exclude ConvTranspose1d upsample weights (.ups.): they go through
                // core_convt's decomposed permute path, not ggml_conv_1d, and the
                // permute below reads the F16 original from c->tensors — swapping
                // them to F32 would feed garbage to permute_convt1d_weight.
                if (kv.first.find(".ups.") != std::string::npos)
                    continue;
                // Route each kernel to a cache on ITS OWN backend so the swap
                // preserves split-load placement. CPU-only mode → all on c->backend.
                const bool on_cpu =
                    have_gpu && w->buffer && cpu_buft && ggml_backend_buffer_get_type(w->buffer) == cpu_buft;
                (on_cpu ? cpu_k : gpu_k).push_back(w);
            }
            c->fc_gpu.bake(c->backend, gpu_k, true);
            if (have_gpu)
                c->fc_cpu.bake(c->backend_cpu, cpu_k, true);
            size_t swapped = 0;
            for (auto& kv : c->tensors) {
                ggml_tensor* w = kv.second;
                ggml_tensor* f = c->fc_gpu.get(w);
                if (f == w)
                    f = c->fc_cpu.get(w);
                if (f != w) {
                    kv.second = f;
                    swapped++;
                }
            }
            if (verbosity >= 1 || std::getenv("CRISPASR_S3GEN_FASTCONV_DEBUG")) {
                fprintf(stderr, "s3gen: FASTCONV ON — baked %zu GPU + %zu CPU F16 conv kernels → F32 (%zu swapped)\n",
                        c->fc_gpu.f32.size(), c->fc_cpu.f32.size(), swapped);
            }
        }
    }

    if (verbosity >= 1) {
        fprintf(stderr, "s3gen: loaded %zu tensors from %s\n", c->tensors.size(), path);
        fprintf(stderr, "s3gen: diffusion noise seed=%u\n", c->noise_seed);
        std::fflush(stderr);
    }

    // Permute ConvTranspose1d weights for decomposed mul_mat + col2im_1d.
    {
        const char* ups_names[3] = {"s3.v.ups.0.weight", "s3.v.ups.1.weight", "s3.v.ups.2.weight"};
        const int n_ups = 3;
        const size_t meta_bytes = ggml_tensor_overhead() * (size_t)n_ups + 4096;
        struct ggml_init_params pp = {meta_bytes, nullptr, true};
        c->ctx_perm = ggml_init(pp);
        std::unique_ptr<float[]> perm_bufs[3];
        for (int i = 0; i < n_ups; i++) {
            auto it = c->tensors.find(ups_names[i]);
            if (it == c->tensors.end())
                continue;
            ggml_tensor* src = it->second;
            perm_bufs[i] = core_convt::permute_convt1d_weight(src);
            c->ups_w_perm[i] =
                ggml_new_tensor_2d(c->ctx_perm, GGML_TYPE_F32, (int)src->ne[2], (int)src->ne[0] * (int)src->ne[1]);
        }
        c->buf_perm = ggml_backend_alloc_ctx_tensors(c->ctx_perm, c->backend);
        for (int i = 0; i < n_ups; i++) {
            if (c->ups_w_perm[i] && perm_bufs[i])
                ggml_backend_tensor_set(c->ups_w_perm[i], perm_bufs[i].get(), 0, ggml_nbytes(c->ups_w_perm[i]));
        }
    }

    // Verify critical tensors exist
    if (!TR(c, "s3.flow.input_embedding.weight") || !TR(c, "s3.flow.encoder_proj.weight") ||
        !TR(c, "s3.flow.spk_embed_affine_layer.weight")) {
        fprintf(stderr, "s3gen: missing critical tensors\n");
        delete c;
        return nullptr;
    }

    // Scheduler
    {
        ggml_backend_t backends[2];
        int n_be = 0;
        backends[n_be++] = c->backend;
        if (c->backend != c->backend_cpu)
            backends[n_be++] = c->backend_cpu;
        // PLAN #83 r9 follow-up #5: parallel=true is required to fix Bug B (CFG
        // uncond pass divergence on M1 Metal when UNet is GPU-resident). With
        // parallel=true sched uses n_copies=4 input-copy slots and event-based
        // synchronisation (ggml_backend_event_record / event_wait) between
        // backends. On Metal that goes through encodeSignalEvent /
        // encodeWaitForEvent commands which carry GPU-cache invalidation
        // semantics; with parallel=false sched falls back to a plain
        // [cmd_buf_last waitUntilCompleted] which does NOT invalidate the
        // GPU's view of a shared-storage Metal buffer that was overwritten
        // by a CPU memcpy between consecutive command-buffer submissions.
        // parallel=true: required for CFG uncond pass correctness on Metal (Bug B).
        // Now always enabled when a GPU backend is present (UNet is GPU by default).
        const bool use_parallel = (c->backend != c->backend_cpu);
        c->sched = ggml_backend_sched_new(backends, nullptr, n_be, 32768, use_parallel, false);
        c->compute_meta.resize(ggml_tensor_overhead() * 32768 + ggml_graph_overhead_custom(32768, false));
    }

    // §208 — opt into the single-all-GPU raw-gallocr cached CFM path. Requires a
    // real GPU backend and the UNet kept on GPU (the CPU/hybrid routes keep the
    // legacy sched path). The F16-dequant CFM weights (dequant_cfm_f16) are
    // already GPU-resident via c->tensors, so the gallocr path picks them up
    // unchanged. Falls back to legacy automatically when unmet.
    {
        const char* g = std::getenv("CRISPASR_S3GEN_UNET_GALLOCR");
        const bool want_gallocr = g && (g[0] == '1' || g[0] == 'y' || g[0] == 'Y');
        c->unet_gallocr_active = want_gallocr && (c->backend != c->backend_cpu) && c->unet_on_gpu;
        if (want_gallocr && !c->unet_gallocr_active && verbosity >= 1) {
            fprintf(stderr,
                    "s3gen: CRISPASR_S3GEN_UNET_GALLOCR requested but unmet "
                    "(GPU=%d, unet_on_gpu=%d) — using legacy sched path\n",
                    (int)(c->backend != c->backend_cpu), (int)c->unet_on_gpu);
        } else if (c->unet_gallocr_active && verbosity >= 1) {
            fprintf(stderr, "s3gen: §208 UNet CFM raw-gallocr cached path ENABLED "
                            "(single-GPU, graph reused across Euler steps)\n");
        }
    }

    // S3Tokenizer V2 — bind from `s3.tok.*` (optional; the field stays
    // empty if the GGUF was produced before module-3 support landed).
    {
        auto& tok = c->s3tok;
        tok.mel_filters = T(c, "s3.tok._mel_filters");
        tok.conv1_w = T(c, "s3.tok.encoder.conv1.weight");
        tok.conv1_b = T(c, "s3.tok.encoder.conv1.bias");
        tok.conv2_w = T(c, "s3.tok.encoder.conv2.weight");
        tok.conv2_b = T(c, "s3.tok.encoder.conv2.bias");
        tok.quant_pd_w = T(c, "s3.tok.quant.cb.pd.weight");
        tok.quant_pd_b = T(c, "s3.tok.quant.cb.pd.bias");

        tok.blocks.assign(6, cb_s3tok_block{});
        for (int il = 0; il < 6; il++) {
            char key[80];
            auto& b = tok.blocks[il];
#define S3TOK_BIND(field, suffix)                                                                                      \
    do {                                                                                                               \
        std::snprintf(key, sizeof(key), "s3.tok.enc.b.%d." suffix, il);                                                \
        b.field = T(c, key);                                                                                           \
    } while (0)
            S3TOK_BIND(attn_ln_w, "attn_ln.weight");
            S3TOK_BIND(attn_ln_b, "attn_ln.bias");
            S3TOK_BIND(attn_q_w, "attn.query.weight");
            S3TOK_BIND(attn_q_b, "attn.query.bias");
            S3TOK_BIND(attn_k_w, "attn.key.weight");
            S3TOK_BIND(attn_k_b, "attn.key.bias");
            S3TOK_BIND(attn_v_w, "attn.value.weight");
            S3TOK_BIND(attn_v_b, "attn.value.bias");
            S3TOK_BIND(attn_out_w, "attn.out.weight");
            S3TOK_BIND(attn_out_b, "attn.out.bias");
            S3TOK_BIND(attn_fsmn_w, "attn.fsmn.weight");
            S3TOK_BIND(mlp_ln_w, "mlp_ln.weight");
            S3TOK_BIND(mlp_ln_b, "mlp_ln.bias");
            S3TOK_BIND(mlp_up_w, "mlp.0.weight");
            S3TOK_BIND(mlp_up_b, "mlp.0.bias");
            S3TOK_BIND(mlp_dn_w, "mlp.2.weight");
            S3TOK_BIND(mlp_dn_b, "mlp.2.bias");
#undef S3TOK_BIND
        }
        if (verbosity >= 2) {
            const bool full = tok.conv1_w && tok.conv2_w && tok.quant_pd_w && tok.blocks[0].attn_q_w;
            fprintf(stderr, "s3gen: s3tok %s\n", full ? "bound" : "tensors absent (older GGUF)");
        }
    }

    // CAMPPlus speaker encoder — module 4 of the native voice clone path.
    // Bind all 815 `s3.se.*` tensors. Optional (older GGUFs may lack them).
    {
        auto& cp = c->s3tok_campplus_unused; // placeholder
        (void)cp;
        auto bind_unit = [&](cb_campplus_unit& u, const char* base) {
            char k[128];
            std::snprintf(k, sizeof(k), "%s.linear.weight", base);
            u.lin_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.linear.bias", base);
            u.lin_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.nl.bn.weight", base);
            u.bn_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.nl.bn.bias", base);
            u.bn_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.nl.bn.running_mean", base);
            u.bn_m = T(c, k);
            std::snprintf(k, sizeof(k), "%s.nl.bn.running_var", base);
            u.bn_v = T(c, k);
        };
        auto bind_resblock = [&](cb_campplus_resblock& b, const char* base) {
            char k[128];
            std::snprintf(k, sizeof(k), "%s.conv1.weight", base);
            b.conv1_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.conv1.bias", base);
            b.conv1_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.bn1.weight", base);
            b.bn1_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.bn1.bias", base);
            b.bn1_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.bn1.running_mean", base);
            b.bn1_m = T(c, k);
            std::snprintf(k, sizeof(k), "%s.bn1.running_var", base);
            b.bn1_v = T(c, k);
            std::snprintf(k, sizeof(k), "%s.conv2.weight", base);
            b.conv2_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.conv2.bias", base);
            b.conv2_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.bn2.weight", base);
            b.bn2_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.bn2.bias", base);
            b.bn2_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.bn2.running_mean", base);
            b.bn2_m = T(c, k);
            std::snprintf(k, sizeof(k), "%s.bn2.running_var", base);
            b.bn2_v = T(c, k);
            std::snprintf(k, sizeof(k), "%s.shortcut.0.weight", base);
            b.sc_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.shortcut.0.bias", base);
            b.sc_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.shortcut.1.weight", base);
            b.sc_bn_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.shortcut.1.bias", base);
            b.sc_bn_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.shortcut.1.running_mean", base);
            b.sc_bn_m = T(c, k);
            std::snprintf(k, sizeof(k), "%s.shortcut.1.running_var", base);
            b.sc_bn_v = T(c, k);
        };
        auto bind_dense_layer = [&](cb_campplus_dense_layer& l, const char* base) {
            char k[128];
            std::snprintf(k, sizeof(k), "%s.nonl1.bn.weight", base);
            l.nonl1_bn_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.nonl1.bn.bias", base);
            l.nonl1_bn_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.nonl1.bn.running_mean", base);
            l.nonl1_bn_m = T(c, k);
            std::snprintf(k, sizeof(k), "%s.nonl1.bn.running_var", base);
            l.nonl1_bn_v = T(c, k);
            std::snprintf(k, sizeof(k), "%s.l1.weight", base);
            l.l1_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.l1.bias", base);
            l.l1_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.nonl2.bn.weight", base);
            l.nonl2_bn_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.nonl2.bn.bias", base);
            l.nonl2_bn_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.nonl2.bn.running_mean", base);
            l.nonl2_bn_m = T(c, k);
            std::snprintf(k, sizeof(k), "%s.nonl2.bn.running_var", base);
            l.nonl2_bn_v = T(c, k);
            std::snprintf(k, sizeof(k), "%s.cam.ll.weight", base);
            l.cam_ll_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.cam.l1.weight", base);
            l.cam_l1_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.cam.l1.bias", base);
            l.cam_l1_b = T(c, k);
            std::snprintf(k, sizeof(k), "%s.cam.l2.weight", base);
            l.cam_l2_w = T(c, k);
            std::snprintf(k, sizeof(k), "%s.cam.l2.bias", base);
            l.cam_l2_b = T(c, k);
        };

        auto& m = c->campplus;
        auto& head = m.head;
        head.conv1_w = T(c, "s3.se.head.conv1.weight");
        head.conv1_b = T(c, "s3.se.head.conv1.bias");
        head.bn1_w = T(c, "s3.se.head.bn1.weight");
        head.bn1_b = T(c, "s3.se.head.bn1.bias");
        head.bn1_m = T(c, "s3.se.head.bn1.running_mean");
        head.bn1_v = T(c, "s3.se.head.bn1.running_var");
        head.conv2_w = T(c, "s3.se.head.conv2.weight");
        head.conv2_b = T(c, "s3.se.head.conv2.bias");
        head.bn2_w = T(c, "s3.se.head.bn2.weight");
        head.bn2_b = T(c, "s3.se.head.bn2.bias");
        head.bn2_m = T(c, "s3.se.head.bn2.running_mean");
        head.bn2_v = T(c, "s3.se.head.bn2.running_var");
        head.layer1.assign(2, cb_campplus_resblock{});
        head.layer2.assign(2, cb_campplus_resblock{});
        for (int i = 0; i < 2; i++) {
            char base[64];
            std::snprintf(base, sizeof(base), "s3.se.head.layer1.%d", i);
            bind_resblock(head.layer1[i], base);
            std::snprintf(base, sizeof(base), "s3.se.head.layer2.%d", i);
            bind_resblock(head.layer2[i], base);
        }
        // First block of each layer downsamples H by 2 (stride=(2,1)).
        head.layer1[0].stride = 2;
        head.layer2[0].stride = 2;

        bind_unit(m.tdnn, "s3.se.xv.tdnn");
        bind_unit(m.transit1, "s3.se.xv.transit1");
        bind_unit(m.transit2, "s3.se.xv.transit2");
        bind_unit(m.transit3, "s3.se.xv.transit3");
        // out_nl is a bare nonlinear (get_nonlinear) — its BN is at
        // `out_nl.bn.*` directly, NOT `out_nl.nl.bn.*` like the other
        // units that wrap a Linear+nonlinear pair.
        m.out_nl.lin_w = nullptr;
        m.out_nl.lin_b = nullptr;
        m.out_nl.bn_w = T(c, "s3.se.xv.out_nl.bn.weight");
        m.out_nl.bn_b = T(c, "s3.se.xv.out_nl.bn.bias");
        m.out_nl.bn_m = T(c, "s3.se.xv.out_nl.bn.running_mean");
        m.out_nl.bn_v = T(c, "s3.se.xv.out_nl.bn.running_var");
        bind_unit(m.dense, "s3.se.xv.dense");

        const int block_layer_counts[3] = {12, 24, 16};
        const int block_dilations[3] = {1, 2, 2};
        cb_campplus_dense_block* blocks_ptr[3] = {&m.block1, &m.block2, &m.block3};
        for (int bi = 0; bi < 3; bi++) {
            auto& blk = *blocks_ptr[bi];
            blk.num_layers = block_layer_counts[bi];
            blk.dilation = block_dilations[bi];
            blk.layers.assign((size_t)blk.num_layers, cb_campplus_dense_layer{});
            for (int li = 0; li < blk.num_layers; li++) {
                char base[80];
                std::snprintf(base, sizeof(base), "s3.se.xv.block%d.tdnnd%d", bi + 1, li + 1);
                bind_dense_layer(blk.layers[(size_t)li], base);
            }
        }

        if (verbosity >= 2) {
            const bool full = m.head.conv1_w && m.tdnn.lin_w && m.dense.lin_w && m.block1.layers.size() == 12 &&
                              m.block1.layers[0].l1_w;
            fprintf(stderr, "s3gen: campplus %s\n", full ? "bound" : "tensors absent (older GGUF)");
        }
    }

    return c;
}

extern "C" void chatterbox_s3gen_set_seed(struct chatterbox_s3gen_context* ctx, uint32_t seed) {
    if (!ctx)
        return;
    ctx->noise_seed = seed;
    mt19937_seed(ctx->noise_rng, seed);
}

// ── Conformer encoder via ggml graph ────────────────────────────
//
// UpsampleConformerEncoder from CosyVoice/ESPnet:
//   embed → pre-lookahead → 6 conformer blocks → upsample 2x →
//   re-embed → 4 conformer blocks → final LayerNorm → project to 80D
//
// Each conformer block:
//   x = x + self_attn(norm_mha(x))   [rel-pos attention, 8 heads]
//   x = x + ffn(norm_ff(x))          [w_1(512→2048) → SiLU → w_2(2048→512)]

// Build one conformer block as ggml ops.
// x: (D, T), returns: (D, T)
static ggml_tensor* build_conformer_block(ggml_context* ctx, ggml_cgraph* gf, chatterbox_s3gen_context* c,
                                          ggml_tensor* x, int seq_len, const char* prefix, int n_heads, int head_dim,
                                          int D, int /*ff_dim*/, ggml_tensor* pos_emb = nullptr) {
    const int TT = seq_len; // renamed to avoid shadowing
    char key[64];
    auto W = [&](const char* suffix) -> ggml_tensor* {
        std::snprintf(key, sizeof(key), "%s.%s", prefix, suffix);
        return core_gguf::try_get(c->tensors, key);
    };

    // ---- Self-attention with LayerNorm ----
    ggml_tensor* nmha_w = W("nmha.weight");
    ggml_tensor* nmha_b = W("nmha.bias");

    ggml_tensor* residual = x;
    // LayerNorm
    ggml_tensor* xn = ggml_norm(ctx, x, 1e-5f);
    if (nmha_w)
        xn = ggml_mul(ctx, xn, nmha_w);
    if (nmha_b)
        xn = ggml_add(ctx, xn, nmha_b);

    // Mark pre-attention norm for first block dump
    if (std::strcmp(prefix + std::strlen(prefix) - 2, ".0") == 0 && std::strstr(prefix, "enc.")) {
        ggml_set_name(xn, "dump_enc0_pre_attn_norm");
        ggml_set_output(xn);
    }

    // Q/K/V projections: (D, TT) → (D, TT)
    ggml_tensor* Q = ggml_mul_mat(ctx, W("sa.lq.weight"), xn);
    ggml_tensor* qb = W("sa.lq.bias");
    if (qb)
        Q = ggml_add(ctx, Q, qb);
    ggml_tensor* K = ggml_mul_mat(ctx, W("sa.lk.weight"), xn);
    ggml_tensor* kb = W("sa.lk.bias");
    if (kb)
        K = ggml_add(ctx, K, kb);
    ggml_tensor* V = ggml_mul_mat(ctx, W("sa.lv.weight"), xn);
    ggml_tensor* vb = W("sa.lv.bias");
    if (vb)
        V = ggml_add(ctx, V, vb);

    // Reshape for multi-head: (D, TT) → (hd, H, TT)
    Q = ggml_reshape_3d(ctx, Q, head_dim, n_heads, TT);
    K = ggml_reshape_3d(ctx, K, head_dim, n_heads, TT);
    V = ggml_reshape_3d(ctx, V, head_dim, n_heads, TT);

    // Check for relative position attention weights
    ggml_tensor* pos_bias_u = W("sa.pbu");
    ggml_tensor* pos_bias_v = W("sa.pbv");
    ggml_tensor* linear_pos_w = W("sa.lp.weight");

    ggml_tensor* attn;
    if (pos_bias_u && pos_bias_v && linear_pos_w && pos_emb) {
        // Relative position multi-headed attention (Transformer-XL / ESPnet style)
        // Q is (hd, H, TT). Transpose to (hd, TT, H) for matmul.
        ggml_tensor* q_t = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3)); // (hd, TT, H)
        ggml_tensor* k_t = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
        ggml_tensor* v_t = ggml_cont(ctx, ggml_permute(ctx, V, 0, 2, 1, 3));

        // Position encoding: p = linear_pos(pos_emb) → reshape to (hd, T_pos, H)
        // pos_emb: (D, T_pos) where T_pos = 2*TT-1 for Espnet relative encoding
        ggml_tensor* p = ggml_mul_mat(ctx, linear_pos_w, pos_emb); // (D, T_pos)
        int T_pos = (int)pos_emb->ne[1];
        p = ggml_reshape_3d(ctx, p, head_dim, n_heads, T_pos);
        p = ggml_cont(ctx, ggml_permute(ctx, p, 0, 2, 1, 3)); // (hd, T_pos, H)

        // Dump linear_pos output for enc.0
        if (std::strcmp(prefix + std::strlen(prefix) - 2, ".0") == 0 && std::strstr(prefix, "enc.")) {
            ggml_tensor* p_dump = ggml_scale(ctx, p, 1.0f);
            ggml_set_name(p_dump, "dump_enc0_linear_pos_out");
            ggml_set_output(p_dump);
            ggml_build_forward_expand(gf, p_dump);
        }

        // pos_bias_u/v: stored as (hd, H) in GGUF (ne[0]=hd, ne[1]=H).
        // Element (d, h) = PyTorch pbu[h][d]. Just reshape to (hd, 1, H)
        // for broadcast add — NO transpose (transpose scrambles head/dim).
        // Cast to F32 if stored as F16 (base chatterbox S3Gen uses F16).
        ggml_tensor* pbu_src = pos_bias_u;
        ggml_tensor* pbv_src = pos_bias_v;
        if (pbu_src->type != GGML_TYPE_F32)
            pbu_src = ggml_cast(ctx, pbu_src, GGML_TYPE_F32);
        if (pbv_src->type != GGML_TYPE_F32)
            pbv_src = ggml_cast(ctx, pbv_src, GGML_TYPE_F32);
        ggml_tensor* pbu = ggml_reshape_3d(ctx, pbu_src, head_dim, 1, n_heads);
        ggml_tensor* pbv = ggml_reshape_3d(ctx, pbv_src, head_dim, 1, n_heads);

        // q_with_bias_u = q + pos_bias_u: (hd, TT, H) + (hd, 1, H) broadcast
        ggml_tensor* q_u = ggml_add(ctx, q_t, pbu);
        ggml_tensor* q_v = ggml_add(ctx, q_t, pbv);

        // matrix_ac = q_with_bias_u @ k^T: (hd, TT, H) @ (hd, TT, H)^T → need per-head matmul
        // Use ggml_mul_mat which does a^T @ b over ne[0]:
        // k_t is (hd, TT, H). For q_u @ k^T per head: we need (TT, TT) per head
        // ggml_mul_mat(k_t, q_u): contracts ne[0]=hd → output (TT, TT, H). Correct!
        ggml_tensor* matrix_ac = ggml_mul_mat(ctx, k_t, q_u); // (TT, TT, H)

        // matrix_bd = q_with_bias_v @ p^T
        ggml_tensor* matrix_bd_raw = ggml_mul_mat(ctx, p, q_v); // (T_pos, TT, H)

        // Dump pre-shift matrix_bd
        if (std::strcmp(prefix + std::strlen(prefix) - 2, ".0") == 0 && std::strstr(prefix, "enc.")) {
            ggml_tensor* bd_raw_dump = ggml_scale(ctx, matrix_bd_raw, 1.0f);
            ggml_set_name(bd_raw_dump, "dump_enc0_bd_pre_shift");
            ggml_set_output(bd_raw_dump);
            ggml_build_forward_expand(gf, bd_raw_dump);
        }

        // Rel_shift: matrix_bd_raw ne=(2T-1, T, H) → (T, T, H)
        // ggml_reshape is a no-op on data (same flat bytes, different ne[]).
        // This matches Python's view() semantics exactly.
        ggml_tensor* matrix_bd = matrix_bd_raw;
        if ((int)matrix_bd->ne[0] != TT) {
            int T_pos = (int)matrix_bd->ne[0]; // 2T-1
            // Step 1: Pad zero on LEFT of ne[0] → (2T, T, H)
            ggml_tensor* zero_col = ggml_scale(
                ctx,
                ggml_cont(ctx, ggml_view_3d(ctx, matrix_bd, 1, TT, n_heads, matrix_bd->nb[1], matrix_bd->nb[2], 0)),
                0.0f);
            matrix_bd = ggml_concat(ctx, zero_col, matrix_bd, 0); // ne=(2T, T, H)

            // Step 2: Reshape (2T, T, H) → (T, 2T, H)
            matrix_bd = ggml_reshape_3d(ctx, matrix_bd, TT, 2 * TT, n_heads);

            // Step 3: Skip first row → ne[1] offset by 1 → (T, 2T-1, H)
            matrix_bd =
                ggml_view_3d(ctx, matrix_bd, TT, T_pos, n_heads, matrix_bd->nb[1], matrix_bd->nb[2], matrix_bd->nb[1]);
            matrix_bd = ggml_cont(ctx, matrix_bd);

            // Step 4: Reshape (T, 2T-1, H) → (2T-1, T, H) — view_as, NOT transpose
            matrix_bd = ggml_reshape_3d(ctx, matrix_bd, T_pos, TT, n_heads);

            // Step 5: Slice ne[0] to T → (T, T, H)
            if ((int)matrix_bd->ne[0] > TT) {
                matrix_bd = ggml_view_3d(ctx, matrix_bd, TT, TT, n_heads, matrix_bd->nb[1], matrix_bd->nb[2], 0);
                matrix_bd = ggml_cont(ctx, matrix_bd);
            }
        }

        // scores = (matrix_ac + matrix_bd) / sqrt(d_k)
        float scale = 1.0f / std::sqrt((float)head_dim);
        ggml_tensor* scores = ggml_add(ctx, matrix_ac, matrix_bd);
        scores = ggml_scale(ctx, scores, scale);

        // Dump score statistics for enc.0
        if (std::strcmp(prefix + std::strlen(prefix) - 2, ".0") == 0 && std::strstr(prefix, "enc.")) {
            ggml_tensor* ac_dump = ggml_scale(ctx, matrix_ac, 1.0f);
            ggml_set_name(ac_dump, "dump_enc0_matrix_ac");
            ggml_set_output(ac_dump);
            ggml_build_forward_expand(gf, ac_dump);
            ggml_tensor* bd_dump = ggml_scale(ctx, matrix_bd, 1.0f);
            ggml_set_name(bd_dump, "dump_enc0_matrix_bd");
            ggml_set_output(bd_dump);
            ggml_build_forward_expand(gf, bd_dump);
            ggml_tensor* sc_dump = ggml_scale(ctx, scores, 1.0f);
            ggml_set_name(sc_dump, "dump_enc0_scores_pre_softmax");
            ggml_set_output(sc_dump);
            ggml_build_forward_expand(gf, sc_dump);
        }

        // Softmax over ne[0] (key dim)
        scores = ggml_soft_max(ctx, scores); // (TT, TT, H)

        // Weighted sum: attn_out = scores @ v
        // v_t is (hd, TT, H). scores is (TT, TT, H).
        // For per-head: out[h] = scores[h] @ v[h] → (TT, hd) per head
        // ggml_mul_mat(v_t, scores): contracts ne[0]. v_t ne[0]=hd, scores ne[0]=TT. No match.
        // Need: scores^T @ v_t per head. But that's awkward.
        // Alternative: use the permuted layout. Let me think...
        // scores: (TT_key, TT_query, H) — attention weights
        // v_t: (hd, TT_key, H)
        // Want: out = sum_k scores[k,q,h] * v[d,k,h] for each (d,q,h)
        // This is: out = v @ scores^T per head → ggml_mul_mat(scores, v_t) with transpose
        // ggml_mul_mat(a, b) = a^T @ b over ne[0]
        // ggml_mul_mat(scores, v_t): a=scores (TT, TT, H), b=v_t (hd, TT, H)
        // contracts ne[0]: scores.ne[0]=TT, v_t.ne[0]=hd. No match!

        // Let me use a different approach: transpose scores to (TT_q, TT_k, H), then mul_mat with v_t
        // scores_t = ggml_cont(ctx, ggml_permute(ctx, scores, 1, 0, 2, 3)); // (TT_q, TT_k, H)
        // ggml_mul_mat(v_t, scores_t): contracts ne[0]. v_t.ne[0]=hd, scores_t.ne[0]=TT_q. Still no.

        // Actually: we want out[d][q][h] = sum_k attn[k][q][h] * v[d][k][h]
        // This is: for each h: out[:,q] = V[:,:] @ attn[:,q]
        // In ggml: ggml_mul_mat(v_t_permuted, attn_col)
        // Let's just fall back to flash_attn_ext with the combined scores
        // Actually the simplest: convert to flash_attn compatible by pre-computing
        // the K with position info baked in. But that's not quite right.

        // Pragmatic approach: just do it with ggml_mul_mat by matching dims
        // v_t: (hd, TT, H), scores: (TT_k, TT_q, H)
        // Transpose v to (TT, hd, H) then mul_mat:
        ggml_tensor* v_p = ggml_cont(ctx, ggml_permute(ctx, v_t, 1, 0, 2, 3)); // (TT, hd, H)
        // ggml_mul_mat(v_p, scores): contracts ne[0]=TT. Output: (hd, TT_q, H). Correct!
        attn = ggml_mul_mat(ctx, v_p, scores); // (hd, TT, H)
        // Permute to head-concatenated layout: (hd, TT, H) → (hd, H, TT)
        // so reshape to (D, TT) gives [h0_d0..h0_d63, h1_d0..h7_d63] per time step,
        // matching Python's transpose(1,2).view(B, T, D) which concatenates heads.
        attn = ggml_cont(ctx, ggml_permute(ctx, attn, 0, 2, 1, 3)); // (hd, H, TT)
        attn = ggml_reshape_2d(ctx, attn, D, TT);
    } else {
        // Fallback: simple scaled dot-product without relative position
        Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3)); // (hd, TT, H)
        K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
        V = ggml_cont(ctx, ggml_permute(ctx, V, 0, 2, 1, 3));
        float scale = 1.0f / std::sqrt((float)head_dim);
        attn = ggml_flash_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f);
        attn = ggml_reshape_2d(ctx, attn, D, TT);
    }

    // Mark raw attention output (before output proj)
    // Use ggml_scale(1.0) as identity op to create a graph node we can read
    if (std::strcmp(prefix + std::strlen(prefix) - 2, ".0") == 0 && std::strstr(prefix, "enc.")) {
        attn = ggml_scale(ctx, attn, 1.0f); // identity — creates a readable node
        ggml_set_name(attn, "dump_enc0_raw_attn");
        ggml_set_output(attn);
    }

    // Output projection
    ggml_tensor* attn_out = ggml_mul_mat(ctx, W("sa.lo.weight"), attn);
    ggml_tensor* lo_b = W("sa.lo.bias");
    if (lo_b)
        attn_out = ggml_add(ctx, attn_out, lo_b);

    if (std::strcmp(prefix + std::strlen(prefix) - 2, ".0") == 0 && std::strstr(prefix, "enc.")) {
        ggml_set_name(attn_out, "dump_enc0_attn_out");
        ggml_set_output(attn_out);
    }

    x = ggml_add(ctx, residual, attn_out);

    // ---- Feedforward with LayerNorm ----
    residual = x;
    ggml_tensor* nff_w = W("nff.weight");
    ggml_tensor* nff_b = W("nff.bias");
    xn = ggml_norm(ctx, x, 1e-5f);
    if (nff_w)
        xn = ggml_mul(ctx, xn, nff_w);
    if (nff_b)
        xn = ggml_add(ctx, xn, nff_b);

    // FFN: w_1 (512→2048) → SiLU → w_2 (2048→512)
    ggml_tensor* ff = ggml_mul_mat(ctx, W("ff.w_1.weight"), xn);
    ggml_tensor* ff_b1 = W("ff.w_1.bias");
    if (ff_b1)
        ff = ggml_add(ctx, ff, ff_b1);
    ff = ggml_silu(ctx, ff);
    ff = ggml_mul_mat(ctx, W("ff.w_2.weight"), ff);
    ggml_tensor* ff_b2 = W("ff.w_2.bias");
    if (ff_b2)
        ff = ggml_add(ctx, ff, ff_b2);

    x = ggml_add(ctx, residual, ff);
    return x;
}

// Build the full conformer encoder graph.
// Returns a ggml_cgraph* with "encoder_out" as the output tensor.
static ggml_cgraph* build_graph_conformer_encoder(chatterbox_s3gen_context* c, int n_tokens_total) {
    const int D = 512;
    const int H = 8;
    const int HD = 64;
    const int FF = 2048;
    const int Tin = n_tokens_total;

    ggml_init_params ip = {c->compute_meta.size(), c->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 32768, false);

    // Input: token IDs
    ggml_tensor* token_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, Tin);
    ggml_set_name(token_ids, "token_ids");
    ggml_set_input(token_ids);

    // Token embedding lookup
    ggml_tensor* emb_w = TR(c, "s3.flow.input_embedding.weight");
    ggml_tensor* x = ggml_get_rows(ctx0, emb_w, token_ids); // (D, Tin)

    // Linear embed: out.0 (512→512) + LayerNorm out.1
    ggml_tensor* lin_w = T(c, "s3.fe.embed.out.0.weight");
    ggml_tensor* lin_b = T(c, "s3.fe.embed.out.0.bias");
    if (lin_w) {
        x = ggml_mul_mat(ctx0, lin_w, x);
        if (lin_b)
            x = ggml_add(ctx0, x, lin_b);
    }
    // LayerNorm (embed.out.1)
    ggml_tensor* ln_w = T(c, "s3.fe.embed.out.1.weight");
    ggml_tensor* ln_b = T(c, "s3.fe.embed.out.1.bias");
    if (ln_w) {
        x = ggml_norm(ctx0, x, 1e-5f);
        x = ggml_mul(ctx0, x, ln_w);
        if (ln_b)
            x = ggml_add(ctx0, x, ln_b);
    }

    // Scale by sqrt(D) — matches EspnetRelPositionalEncoding.xscale
    x = ggml_scale(ctx0, x, std::sqrt((float)D));

    ggml_set_name(x, "dump_after_embed");
    ggml_set_output(x);

    // Pre-lookahead conv (causal): conv1(k=4, pad_left=3) + LeakyReLU + conv2(k=3, pad_left=2) + residual
    {
        ggml_tensor* pla_c1_w = T(c, "s3.fe.pla.conv1.weight");
        ggml_tensor* pla_c1_b = T(c, "s3.fe.pla.conv1.bias");
        ggml_tensor* pla_c2_w = T(c, "s3.fe.pla.conv2.weight");
        ggml_tensor* pla_c2_b = T(c, "s3.fe.pla.conv2.bias");
        if (pla_c1_w && pla_c2_w) {
            ggml_tensor* residual = x;
            // x is (D=512, Tin) from embedding. Conv1d expects (T, C_in) → transpose.
            x = ggml_cont(ctx0, ggml_transpose(ctx0, x)); // now (Tin, D=512)

            // Helper: pad one side (left or right) with zeros from x via scale(0),
            // then conv with pad=0
            auto padded_conv1d = [&](ggml_tensor* input, ggml_tensor* w, ggml_tensor* b, int pad_size,
                                     bool pad_right) -> ggml_tensor* {
                ggml_tensor* pad_view =
                    ggml_cont(ctx0, ggml_view_2d(ctx0, input, pad_size, (int)input->ne[1], input->nb[1], 0));
                ggml_tensor* zeros = ggml_scale(ctx0, pad_view, 0.0f);
                ggml_tensor* padded;
                if (pad_right) {
                    padded = ggml_concat(ctx0, input, zeros, 0); // [x, zeros]
                } else {
                    padded = ggml_concat(ctx0, zeros, input, 0); // [zeros, x]
                }
                ggml_tensor* out = ggml_conv_1d(ctx0, w, padded, 1, 0, 1);
                if (b)
                    out = ggml_add(ctx0, out, ggml_reshape_2d(ctx0, b, 1, (int)b->ne[0]));
                return out;
            };

            // Conv1(k=4, RIGHT-pad 3): lookahead conv — looks 3 steps into the future
            x = padded_conv1d(x, pla_c1_w, pla_c1_b, 3, /*pad_right=*/true);
            ggml_set_name(x, "dump_pla_conv1");
            ggml_set_output(x);
            x = ggml_leaky_relu(ctx0, x, 0.01f, false); // Python default slope=0.01

            // Conv2(k=3, LEFT-pad 2): causal conv
            x = padded_conv1d(x, pla_c2_w, pla_c2_b, 2, /*pad_right=*/false);
            // Transpose back to (D, Tin) to match residual layout
            x = ggml_cont(ctx0, ggml_transpose(ctx0, x)); // (D, Tin)
            // Residual
            x = ggml_add(ctx0, x, residual);
        }
    }

    // Mark PLA output for dump
    ggml_set_name(x, "dump_after_pla");
    ggml_set_output(x);

    // Generate Espnet-style relative positional encoding: sinusoidal, shape (D, 2*T-1)
    // pe[i] = sin(pos * freq) for even dims, cos(pos * freq) for odd dims
    // pos ranges from -(T-1) to +(T-1), freq = 1/10000^(2i/D)
    int T_pos_pre = 2 * Tin - 1;
    ggml_tensor* pos_emb_pre = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, D, T_pos_pre);
    ggml_set_name(pos_emb_pre, "pos_emb_pre");
    ggml_set_input(pos_emb_pre);

    // 6 conformer blocks (pre-upsample)
    for (int i = 0; i < 6; i++) {
        char prefix[32];
        std::snprintf(prefix, sizeof(prefix), "s3.fe.enc.%d", i);
        x = build_conformer_block(ctx0, gf, c, x, Tin, prefix, H, HD, D, FF, pos_emb_pre);
        char dname[32];
        std::snprintf(dname, sizeof(dname), "dump_enc_%d", i);
        ggml_set_name(x, dname);
        ggml_set_output(x);
    }

    // Upsample 2x: interpolate → pad → conv
    // Nearest-neighbor upsample: (D, T) → (D, 2T)
    int T2 = Tin * 2;
    // ggml doesn't have a direct upsample op, so we use repeat
    // Reshape (D, T) → (D, T, 1) → repeat along dim 2 → (D, T, 2) → reshape (D, 2T)
    ggml_tensor* x_3d = ggml_reshape_3d(ctx0, x, D, Tin, 1);
    ggml_tensor* x_up = ggml_repeat_4d(ctx0, x_3d, D, Tin, 2, 1);
    // Interleave: need to transpose the last two dims then flatten
    x_up = ggml_permute(ctx0, x_up, 0, 2, 1, 3); // (D, 2, T)
    x_up = ggml_cont(ctx0, x_up);
    x = ggml_reshape_2d(ctx0, x_up, D, T2);

    // Upsample1D conv: left-pad(4) → Conv1d(512, 512, k=5, s=1, pad=0)
    // Python: F.pad(x, (stride*2, 0)) → conv → output same length as input
    {
        ggml_tensor* ul_w = T(c, "s3.fe.ul.conv.weight");
        ggml_tensor* ul_b = T(c, "s3.fe.ul.conv.bias");
        if (ul_w) {
            // x is (D, T2). Conv1d expects (T, C) → transpose
            ggml_tensor* xt = ggml_cont(ctx0, ggml_transpose(ctx0, x)); // (T2, D)
            // Left-pad by 4 zeros
            ggml_tensor* pad_view = ggml_cont(ctx0, ggml_view_2d(ctx0, xt, 4, (int)xt->ne[1], xt->nb[1], 0));
            ggml_tensor* zeros = ggml_scale(ctx0, pad_view, 0.0f);
            ggml_tensor* padded = ggml_concat(ctx0, zeros, xt, 0); // (T2+4, D)
            // Conv1d(k=5, s=1, pad=0): output length = T2+4-5+1 = T2
            ggml_tensor* conv_out = ggml_conv_1d(ctx0, ul_w, padded, 1, 0, 1);
            if (ul_b)
                conv_out = ggml_add(ctx0, conv_out, ggml_reshape_2d(ctx0, ul_b, 1, (int)ul_b->ne[0]));
            // conv_out is (T2, D) — transpose back to (D, T2)
            x = ggml_cont(ctx0, ggml_transpose(ctx0, conv_out)); // (D, T2)
        }
    }

    // Re-embed: up_embed.out.0 (Linear) + up_embed.out.1 (LayerNorm)
    ggml_tensor* uemb_w = T(c, "s3.fe.uemb.out.0.weight");
    ggml_tensor* uemb_b = T(c, "s3.fe.uemb.out.0.bias");
    if (uemb_w) {
        x = ggml_mul_mat(ctx0, uemb_w, x);
        if (uemb_b)
            x = ggml_add(ctx0, x, uemb_b);
    }
    ggml_tensor* uln_w = T(c, "s3.fe.uemb.out.1.weight");
    ggml_tensor* uln_b = T(c, "s3.fe.uemb.out.1.bias");
    if (uln_w) {
        x = ggml_norm(ctx0, x, 1e-5f);
        x = ggml_mul(ctx0, x, uln_w);
        if (uln_b)
            x = ggml_add(ctx0, x, uln_b);
    }

    // xscale — same as pre-embed path; Python's up_embed uses RelPositionalEncoding
    // which multiplies x * sqrt(d_model) inside its forward()
    x = ggml_scale(ctx0, x, std::sqrt((float)D));

    // Generate pos encoding for upsampled sequence
    int T_pos_post = 2 * T2 - 1;
    ggml_tensor* pos_emb_post = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, D, T_pos_post);
    ggml_set_name(pos_emb_post, "pos_emb_post");
    ggml_set_input(pos_emb_post);

    // 4 conformer blocks (post-upsample)
    for (int i = 0; i < 4; i++) {
        char prefix[32];
        std::snprintf(prefix, sizeof(prefix), "s3.fe.ue.%d", i);
        x = build_conformer_block(ctx0, gf, c, x, T2, prefix, H, HD, D, FF, pos_emb_post);
    }

    // Final LayerNorm
    ggml_tensor* an_w = T(c, "s3.fe.an.weight");
    ggml_tensor* an_b = T(c, "s3.fe.an.bias");
    if (an_w) {
        x = ggml_norm(ctx0, x, 1e-5f);
        x = ggml_mul(ctx0, x, an_w);
        if (an_b)
            x = ggml_add(ctx0, x, an_b);
    }

    // Project to 80D: encoder_proj (80, 512)
    ggml_tensor* proj_w = TR(c, "s3.flow.encoder_proj.weight");
    ggml_tensor* proj_b = T(c, "s3.flow.encoder_proj.bias");
    x = ggml_mul_mat(ctx0, proj_w, x);
    if (proj_b)
        x = ggml_add(ctx0, x, proj_b);

    ggml_set_name(x, "encoder_out");
    ggml_build_forward_expand(gf, x);
    ggml_free(ctx0);
    return gf;
}

// Run the conformer encoder via ggml graph.
// Returns (80, T_mel) channel-first mel-space encoder output.
static std::vector<float> run_conformer_encoder(chatterbox_s3gen_context* c, const int32_t* speech_tokens, int n_tokens,
                                                const int32_t* prompt_tokens, int n_prompt) {
    const int total = n_prompt + n_tokens;
    const int T_mel = total * 2; // 2x upsample

    // Build token ID array: [prompt | speech]
    std::vector<int32_t> all_tokens(total);
    if (n_prompt > 0)
        std::memcpy(all_tokens.data(), prompt_tokens, n_prompt * sizeof(int32_t));
    std::memcpy(all_tokens.data() + n_prompt, speech_tokens, n_tokens * sizeof(int32_t));

    // Build and run graph
    ggml_cgraph* gf = build_graph_conformer_encoder(c, total);
    ggml_backend_sched_reset(c->sched);
    s3gen_maybe_pin_graph_to_cpu(c, gf, s3gen_subgraph::encoder);
    if (!ggml_backend_sched_alloc_graph(c->sched, gf)) {
        fprintf(stderr, "s3gen: failed to alloc conformer graph\n");
        return {};
    }
    if (c->verbosity >= 2 || s3gen_env_force_cpu(s3gen_subgraph::encoder)) {
        // Diagnostic for the GPU-bisect. NOTE: when *_CPU=1 we expect a high
        // n_splits; in practice the ggml sched's "upgrade to higher-prio
        // backend" pass undoes many of our user-set CPU assignments, so the
        // pin approach is not equivalent to running on CPU. See the
        // chatterbox-gpu-bug-is-s3gen handover-prompts/ note (2026-05-19).
        fprintf(stderr, "s3gen: [encoder post-alloc] n_splits=%d (pin=%d)\n", ggml_backend_sched_get_n_splits(c->sched),
                s3gen_env_force_cpu(s3gen_subgraph::encoder) ? 1 : 0);
    }

    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "token_ids"), all_tokens.data(), 0, total * sizeof(int32_t));

    // Fill sinusoidal relative positional encodings (EspnetRelPositionalEncoding).
    // Python builds pe_positive[0..T-1] = sin/cos(pos*freq), flips it, then
    // appends pe_negative[1..T-1]. Result: index 0 = position +(T-1) (most
    // positive), index T-1 = position 0, index 2T-2 = position -(T-1).
    // In ggml layout: (D, 2T-1) with ne[0]=D, ne[1]=2T-1
    auto fill_pos_enc = [&](const char* name, int T) {
        ggml_tensor* pe_t = ggml_graph_get_tensor(gf, name);
        if (!pe_t)
            return;
        int T_pos = 2 * T - 1;
        const int D = 512;
        std::vector<float> pe_data((size_t)D * T_pos);
        for (int p = 0; p < T_pos; p++) {
            float pos = (float)((T - 1) - p); // +(T-1) to -(T-1), matching Python
            for (int i = 0; i < D / 2; i++) {
                float freq = 1.0f / std::pow(10000.0f, (float)(2 * i) / (float)D);
                pe_data[p * D + 2 * i] = std::sin(pos * freq);
                pe_data[p * D + 2 * i + 1] = std::cos(pos * freq);
            }
        }
        ggml_backend_tensor_set(pe_t, pe_data.data(), 0, pe_data.size() * sizeof(float));
    };
    fill_pos_enc("pos_emb_pre", total);
    fill_pos_enc("pos_emb_post", T_mel);

    // Two-pass execution: first compute to get matrix_bd_raw, then apply
    // CPU-side rel_shift and re-run for the attention + FFN.
    if (core_sched_prof::compute(c->sched, gf, "chatterbox.encoder") != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "s3gen: conformer compute failed\n");
        return {};
    }

    // Single-pass: rel_shift is now computed in the ggml graph via
    // pad+reshape+view+permute+slice (matching Python's view semantics).

    // Dump per-layer RMS if CRISPASR_S3GEN_DUMP=1
    {
        const char* dump_env = std::getenv("CRISPASR_S3GEN_DUMP");
        if (dump_env && dump_env[0] == '1') {
            auto dump_rms = [&](const char* name) {
                ggml_tensor* t = ggml_graph_get_tensor(gf, name);
                if (!t)
                    return;
                size_t n = ggml_nelements(t);
                std::vector<float> d(n);
                ggml_backend_tensor_get(t, d.data(), 0, n * sizeof(float));
                float rms = 0;
                for (auto v : d)
                    rms += v * v;
                rms = std::sqrt(rms / n);
                fprintf(stderr, "s3gen[enc]: %-16s ne=(%lld,%lld) rms=%.6f\n", name, (long long)t->ne[0],
                        (long long)t->ne[1], rms);
            };
            dump_rms("dump_after_embed");
            dump_rms("dump_pla_conv1");
            dump_rms("dump_after_pla");
            dump_rms("dump_enc0_pre_attn_norm");
            dump_rms("dump_enc0_linear_pos_out");
            dump_rms("dump_enc0_bd_pre_shift");
            dump_rms("dump_enc0_matrix_ac");
            dump_rms("dump_enc0_bd_pre_shift");
            dump_rms("dump_enc0_matrix_bd");
            // Element-level dump: head 0, first 5x5 of matrix_bd for diff comparison
            // matrix_bd: ne[0]=TT, ne[1]=TT, ne[2]=H. Element (k, q, h) at data[h*TT*TT + q*TT + k]
            {
                ggml_tensor* bd_t = ggml_graph_get_tensor(gf, "dump_enc0_matrix_bd");
                if (bd_t) {
                    int ne0 = (int)bd_t->ne[0];
                    int ne1 = (int)bd_t->ne[1];
                    int ne2 = (bd_t->ne[2] > 1) ? (int)bd_t->ne[2] : 1;
                    size_t n = ggml_nelements(bd_t);
                    std::vector<float> bd(n);
                    ggml_backend_tensor_get(bd_t, bd.data(), 0, n * sizeof(float));
                    fprintf(stderr, "s3gen[enc]: matrix_bd ne=(%d,%d,%d) total=%zu\n", ne0, ne1, ne2, n);
                    // For head 0: data layout depends on ne ordering
                    // ne[0]=key, ne[1]=query, ne[2]=head. Element (k,q,h) at h*ne1*ne0 + q*ne0 + k
                    // Also dump pre-shift bd
                    {
                        ggml_tensor* bdr = ggml_graph_get_tensor(gf, "dump_enc0_bd_pre_shift");
                        if (bdr) {
                            int ne0r = (int)bdr->ne[0], ne1r = (int)bdr->ne[1];
                            size_t nr = ggml_nelements(bdr);
                            std::vector<float> bdr_d(nr);
                            ggml_backend_tensor_get(bdr, bdr_d.data(), 0, nr * sizeof(float));
                            fprintf(stderr, "s3gen[enc]: bd_pre_shift ne=(%d,%d,%lld) first 10: ", ne0r, ne1r,
                                    (long long)bdr->ne[2]);
                            for (int i = 0; i < 10 && i < (int)nr; i++)
                                fprintf(stderr, "%.2f ", bdr_d[i]);
                            fprintf(stderr, "\n");
                        }
                    }
                    // Print first 5 values and a 5x5 block
                    fprintf(stderr, "s3gen[enc]: matrix_bd first 10 raw: ");
                    for (int i = 0; i < 10 && i < (int)n; i++)
                        fprintf(stderr, "%.2f ", bd[i]);
                    fprintf(stderr, "\n");
                    fprintf(stderr, "s3gen[enc]: matrix_bd h0 [q=0:5, k=0:5]:\n");
                    for (int q = 0; q < 5; q++) {
                        fprintf(stderr, "s3gen[enc]:  ");
                        for (int k = 0; k < 5; k++)
                            fprintf(stderr, " %8.2f", bd[q * ne0 + k]);
                        fprintf(stderr, "\n");
                    }
                    // Python reference h0 [0:5,0:5]:
                    fprintf(stderr, "s3gen[enc]: Python ref h0 [0:5,0:5]:\n");
                    fprintf(stderr, "s3gen[enc]:   [24.70, 23.75, 20.29, 15.85, 12.23]\n");
                    fprintf(stderr, "s3gen[enc]:   [32.29, 50.34, 60.43, 60.74, 54.70]\n");
                    fprintf(stderr, "s3gen[enc]:   [18.26, 38.67, 56.16, 64.84, 64.05]\n");
                    fprintf(stderr, "s3gen[enc]:   [-1.14, 16.49, 39.36, 59.26, 69.95]\n");
                    fprintf(stderr, "s3gen[enc]:   [-9.08, -1.82, 16.95, 41.58, 63.07]\n");
                }
            }
            dump_rms("dump_enc0_scores_pre_softmax");
            dump_rms("dump_enc0_raw_attn");
            dump_rms("dump_enc0_attn_out");
            for (int i = 0; i < 6; i++) {
                char dn[32];
                std::snprintf(dn, sizeof(dn), "dump_enc_%d", i);
                dump_rms(dn);
            }
        }
    }

    ggml_tensor* out = ggml_graph_get_tensor(gf, "encoder_out");
    // out shape: (80, T_mel)
    std::vector<float> h(80 * T_mel);
    ggml_backend_tensor_get(out, h.data(), 0, h.size() * sizeof(float));

    // Convert from (80, T_mel) row-major to (80, T_mel) channel-first
    // ggml stores as ne[0]=80 (fast), ne[1]=T_mel (slow)
    // We need (80, T_mel) where element [ch][t] = h[t * 80 + ch]
    // Transpose to get channel-first
    std::vector<float> h_cf(80 * T_mel);
    for (int t = 0; t < T_mel; t++) {
        for (int ch = 0; ch < 80; ch++) {
            h_cf[ch * T_mel + t] = h[t * 80 + ch];
        }
    }

    return h_cf;
}

// ── Sinusoidal positional embedding ──────────────────────────────

static std::vector<float> sinusoidal_embedding(float t_val, int dim) {
    // Same as SinusoidalPosEmb in matcha/decoder.py (scale=1000 applied to t)
    t_val *= 1000.0f;
    std::vector<float> emb(dim);
    int half = dim / 2;
    float log_term = std::log(10000.0f) / (float)(half - 1);
    for (int i = 0; i < half; i++) {
        float freq = std::exp(-(float)i * log_term);
        emb[i] = std::sin(t_val * freq);
        emb[half + i] = std::cos(t_val * freq);
    }
    return emb;
}

// ── UNet1D denoiser (ConditionalDecoder) ────────────────────────
//
// The denoiser estimates the velocity field v(x_t, t, conditioning)
// for the flow matching ODE. Architecture:
//   - Time: sinusoidal(320) → MLP(320→1024→1024)
//   - Input: concat [x(80), mu(80), spks_repeat(80), cond(80)] = (320, T)
//   - 1 down block: CausalResnet(320→256) + 4 BasicTransformer(256) + CausalConv(256)
//   - 12 mid blocks: CausalResnet(256→256) + 4 BasicTransformer(256)
//   - 1 up block: CausalResnet(512→256) + 4 BasicTransformer(256) + CausalConv(256)
//   - final: CausalBlock(256→256) + Conv1d(256→80)
//
// For each CFM step, we build a ggml graph for the full denoiser forward.

// Helper: causal conv1d — left-pad by (kernel_size - 1), then conv with padding=0
static ggml_tensor* causal_conv1d(ggml_context* ctx, ggml_tensor* x, // input: (T, C_in) in ggml layout
                                  ggml_tensor* weight,               // conv weight: (K, C_in, C_out)
                                  ggml_tensor* bias                  // (C_out) or nullptr
) {
    // Causal conv needs left-padding by (K-1).
    // ggml_pad only pads on the right side.
    // Use symmetric padding in ggml_conv_1d then crop the right side.
    int K = (int)weight->ne[0];
    int pad = K - 1; // total padding we need
    // Use ggml_conv_1d with padding = K-1, then crop K-1 from the right
    ggml_tensor* y = ggml_conv_1d(ctx, weight, x, 1, pad, 1);
    // y has T_out = T + 2*pad - K + 1 = T + pad. Need T, so crop pad from right.
    int T_out = (int)y->ne[0];
    int T_want = (int)x->ne[0];
    if (T_out > T_want) {
        y = ggml_view_2d(ctx, y, T_want, (int)y->ne[1], y->nb[1], 0);
        y = ggml_cont(ctx, y);
    }
    if (bias) {
        // y is (T, C_out), bias is (C_out,) — reshape to (1, C_out) to broadcast
        ggml_tensor* b2d = ggml_reshape_2d(ctx, bias, 1, (int)bias->ne[0]);
        y = ggml_add(ctx, y, b2d);
    }
    return y;
}

// Helper: Mish = x * tanh(softplus(x)).
// Uses ggml_softplus (single fused kernel with overflow guard for x > 20) instead
// of the earlier hand-roll log(exp(x)+1) chain built from exp/div/add/log. The
// hand-roll fabricated the +1 via exp(x)/exp(x), which yields NaN whenever exp(x)
// overflows to inf or underflows to 0 — and the 4-op cascade also accumulated
// roughly 4× more per-element rounding than the native softplus, which the CFM
// Euler solver then amplified across 10 steps on GPU. PLAN #83 round 6.
static ggml_tensor* s3gen_mish(ggml_context* ctx, ggml_tensor* x, bool cpu) {
    if (cpu)
        return core_cpu_mish::mish(ctx, x);
    return ggml_mul(ctx, x, ggml_tanh(ctx, ggml_softplus(ctx, x)));
}

static ggml_tensor* causal_block1d(ggml_context* ctx, ggml_tensor* x, // (C, T)
                                   ggml_tensor* conv_w, ggml_tensor* conv_b, ggml_tensor* ln_w, ggml_tensor* ln_b,
                                   bool cpu) {
    // PLAN #83 r9 follow-up #3: probe intermediates of one specific causal_block1d
    // call to bisect within the first resnet block. Set
    // CRISPASR_S3GEN_UNET_PROBE_BLOCK1=<N> where N is the (0-based) sequential
    // index of the causal_block1d call within ONE UNet graph build. The first
    // call (db.0.0.b1) is N=0; the second (db.0.0.b2) is N=1; etc. Each call
    // names + marks 5 intermediates as dump_probe_*; combine with
    // CRISPASR_S3GEN_DUMP_UNET + CRISPASR_S3GEN_DUMP_UNET_NO_AUTO_MARK to
    // capture the values without the implicit mark cascade.
    static int s_block1d_call_idx = 0;
    const char* probe_env = std::getenv("CRISPASR_S3GEN_UNET_PROBE_BLOCK1");
    const int probe_target = probe_env ? std::atoi(probe_env) : -1;
    bool probe_this = (probe_target >= 0 && s_block1d_call_idx == probe_target);
    s_block1d_call_idx++;

    auto probe_name = [&](ggml_tensor* t, const char* stage) {
        if (!probe_this)
            return;
        char nm[64];
        std::snprintf(nm, sizeof(nm), "dump_probe_%s", stage);
        ggml_set_name(t, nm);
        ggml_set_output(t);
    };

    if (probe_this) {
        // Inline causal_conv1d's body to expose im2col + mul_mat intermediates.
        int K = (int)conv_w->ne[0];
        int pad = K - 1;
        const enum ggml_type im2col_type =
            (conv_w->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F32) ? GGML_TYPE_F32 : GGML_TYPE_F16;
        ggml_tensor* im2col = ggml_im2col(ctx, conv_w, x, 1, 0, pad, 0, 1, 0, false, im2col_type);
        probe_name(im2col, "after_im2col");
        ggml_tensor* a_mat = (im2col_type == GGML_TYPE_F32 && conv_w->type != GGML_TYPE_F32)
                                 ? ggml_cast(ctx, conv_w, GGML_TYPE_F32)
                                 : conv_w;
        ggml_tensor* mm = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]),
                                       ggml_reshape_2d(ctx, a_mat, a_mat->ne[0] * a_mat->ne[1], a_mat->ne[2]));
        probe_name(mm, "after_mul_mat");
        ggml_tensor* y = ggml_reshape_3d(ctx, mm, im2col->ne[1], conv_w->ne[2], im2col->ne[2]);
        int T_out = (int)y->ne[0];
        int T_want = (int)x->ne[0];
        if (T_out > T_want) {
            y = ggml_view_2d(ctx, y, T_want, (int)y->ne[1], y->nb[1], 0);
            y = ggml_cont(ctx, y);
        }
        if (conv_b) {
            ggml_tensor* b2d = ggml_reshape_2d(ctx, conv_b, 1, (int)conv_b->ne[0]);
            y = ggml_add(ctx, y, b2d);
        }
        x = y;
    } else {
        x = causal_conv1d(ctx, x, conv_w, conv_b);
    }
    probe_name(x, "after_conv1d");
    x = ggml_cont(ctx, ggml_transpose(ctx, x)); // (C, T)
    probe_name(x, "after_transpose_in");
    x = ggml_norm(ctx, x, 1e-5f);
    probe_name(x, "after_norm");
    if (ln_w) {
        x = ggml_mul(ctx, x, ln_w);
        probe_name(x, "after_ln_mul");
    }
    if (ln_b) {
        x = ggml_add(ctx, x, ln_b);
        probe_name(x, "after_ln_bias");
    }
    x = ggml_cont(ctx, ggml_transpose(ctx, x)); // (T, C)
    probe_name(x, "after_transpose_out");
    x = s3gen_mish(ctx, x, cpu);
    probe_name(x, "after_mish");
    return x;
}

// PLAN #83 r9: F32-precision mul_mat for the UNet1D denoiser. The CFM solver
// runs 10 Euler steps × 396 mul_mats through the UNet; the ~1e-4 per-element
// drift from FP16 GPU accumulators compounds 1000× into garbled audio. Setting
// GGML_PREC_F32 on each call dispatches to the high-precision kernel variant
// (Metal: kernel_mul_mm_*_hp; CUDA cuBLAS path: CUBLAS_COMPUTE_32F).
static ggml_tensor* mul_mat_hp(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b) {
    ggml_tensor* r = ggml_mul_mat(ctx, a, b);
    ggml_prec_set_acc(r, GGML_PREC_F32);
    return r;
}

// Helper: CausalResnetBlock1D — block1 + time_mlp + block2 + residual.
static ggml_tensor* causal_resnet_block(ggml_context* ctx, ggml_tensor* x, ggml_tensor* t_emb,
                                        chatterbox_s3gen_context* c, const char* prefix, ggml_tensor* /*mask*/) {
    char key[64];
    auto W = [&](const char* suffix) -> ggml_tensor* {
        std::snprintf(key, sizeof(key), "%s.%s", prefix, suffix);
        return core_gguf::try_get(c->tensors, key);
    };

    ggml_tensor* residual = x;

    // block1: CausalConv1d(k=3) + LayerNorm + Mish
    x = causal_block1d(ctx, x, W("b1.0.weight"), W("b1.0.bias"), W("b1.2.weight"), W("b1.2.bias"), !c->unet_on_gpu);

    // Time MLP: Mish → linear(1024 → C_out) → add broadcast over T
    ggml_tensor* t_proj_in = s3gen_mish(ctx, t_emb, !c->unet_on_gpu);
    ggml_tensor* t_proj = mul_mat_hp(ctx, W("mlp.1.weight"), t_proj_in);
    ggml_tensor* t_b = W("mlp.1.bias");
    if (t_b)
        t_proj = ggml_add(ctx, t_proj, t_b);
    t_proj = ggml_reshape_2d(ctx, t_proj, 1, (int)t_proj->ne[0]);
    x = ggml_add(ctx, x, t_proj);

    // block2: CausalConv1d(k=3) + LayerNorm + Mish
    x = causal_block1d(ctx, x, W("b2.0.weight"), W("b2.0.bias"), W("b2.2.weight"), W("b2.2.bias"), !c->unet_on_gpu);

    // Residual conv (if dimensions differ)
    ggml_tensor* rc_w = W("rc.weight");
    if (rc_w) {
        ggml_tensor* rc_b = W("rc.bias");
        // PLAN #83 r9 follow-up #5: rc.weight is a kernel-size-1 conv (a
        // pointwise channel-mix matmul wrapped in conv1d). For KW=1, the
        // im2col step that ggml_conv_1d generates dispatches Metal's
        // kernel_im2col_f32 with a 1×1×1 threadgroup — a rare edge case
        // that appears to be the manifestation of Bug B (R9 follow-up #5
        // localized the cos=0.022 divergence between Path X and Path Y
        // to this op specifically). Bypass the conv1d wrapper and emit
        // a direct mul_mat: transpose residual (T, IC) → (IC, T), then
        // mul_mat(res_T, rc_w_2d) → (T, OC). Gated on
        // CRISPASR_S3GEN_RC_AS_MUL_MAT=1 for the experiment.
        const char* rc_alt = std::getenv("CRISPASR_S3GEN_RC_AS_MUL_MAT");
        if (rc_w->ne[0] == 1 && rc_alt && rc_alt[0] == '1') {
            ggml_tensor* rc_w_2d = ggml_reshape_2d(ctx, rc_w, rc_w->ne[1], rc_w->ne[2]); // (IC, OC)
            ggml_tensor* res_T = ggml_cont(ctx, ggml_transpose(ctx, residual));          // (T, IC) → (IC, T)
            residual = ggml_mul_mat(ctx, res_T, rc_w_2d);                                // → (T, OC)
        } else {
            residual = ggml_conv_1d(ctx, rc_w, residual, 1, 0, 1);
        }
        if (rc_b)
            residual = ggml_add(ctx, residual, ggml_reshape_2d(ctx, rc_b, 1, (int)rc_b->ne[0]));
    }

    // PLAN #83 r9 follow-up #5: probe the residual conv (rc) output specifically.
    // Bug B investigation showed dump_db_resnet diverges between Path X and Y
    // while b1/b2 outputs are identical, implicating the residual conv path.
    // CRISPASR_S3GEN_UNET_PROBE_RC_OUT=1 marks rc's output as a dump tensor.
    if (std::strcmp(prefix, "s3.fd.db.0.0") == 0 && rc_w &&
        std::getenv("CRISPASR_S3GEN_UNET_PROBE_RC_OUT") != nullptr) {
        ggml_set_name(residual, "dump_rc_out_db00");
        ggml_set_output(residual);
    }

    return ggml_add(ctx, x, residual);
}

// Helper: BasicTransformerBlock — norm1 → self-attn → norm3 → FF(GEGLU)
static ggml_tensor* basic_transformer_block(ggml_context* ctx, ggml_tensor* x, // (C, T) channels-first
                                            chatterbox_s3gen_context* c, const char* prefix,
                                            ggml_tensor* attn_mask, // causal mask or nullptr
                                            int n_heads, int head_dim) {
    char key[64];
    auto W = [&](const char* suffix) -> ggml_tensor* {
        std::snprintf(key, sizeof(key), "%s.%s", prefix, suffix);
        return core_gguf::try_get(c->tensors, key);
    };

    int TT = (int)x->ne[0];

    // Transpose to (T, C) for attention
    ggml_tensor* xt = ggml_cont(ctx, ggml_transpose(ctx, x)); // (T, C)

    // norm1 → self-attention
    ggml_tensor* residual = xt;
    ggml_tensor* xn = ggml_norm(ctx, xt, 1e-5f);
    ggml_tensor* n1w = W("norm1.weight");
    ggml_tensor* n1b = W("norm1.bias");
    if (n1w)
        xn = ggml_mul(ctx, xn, n1w);
    if (n1b)
        xn = ggml_add(ctx, xn, n1b);

    // Q/K/V projections (no bias on Q/K/V, bias on output)
    ggml_tensor* Q = mul_mat_hp(ctx, W("attn1.q.weight"), xn);
    ggml_tensor* K = mul_mat_hp(ctx, W("attn1.k.weight"), xn);
    ggml_tensor* V = mul_mat_hp(ctx, W("attn1.v.weight"), xn);

    // Multi-head attention: reshape (T, n_heads*2*hd) → (2*hd, T, n_heads)
    // Wait: Q/K/V are (T, 512) where 512 = n_heads(8) * head_dim(64)
    int proj_dim = n_heads * head_dim; // 512
    Q = ggml_reshape_3d(ctx, Q, head_dim, n_heads, TT);
    K = ggml_reshape_3d(ctx, K, head_dim, n_heads, TT);
    V = ggml_reshape_3d(ctx, V, head_dim, n_heads, TT);

    Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
    K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
    V = ggml_cont(ctx, ggml_permute(ctx, V, 0, 2, 1, 3));

    float scale = 1.0f / std::sqrt((float)head_dim);
    ggml_tensor* attn = ggml_flash_attn_ext(ctx, Q, K, V, attn_mask, scale, 0.0f, 0.0f);
    attn = ggml_reshape_2d(ctx, attn, proj_dim, TT); // (T, 512)

    // Output projection
    attn = mul_mat_hp(ctx, W("attn1.o.weight"), attn);
    ggml_tensor* o_b = W("attn1.o.bias");
    if (o_b)
        attn = ggml_add(ctx, attn, o_b);

    xt = ggml_add(ctx, residual, attn);

    // norm3 → FF (GEGLU pattern: up_proj with 2x output, split, gate)
    residual = xt;
    xn = ggml_norm(ctx, xt, 1e-5f);
    ggml_tensor* n3w = W("norm3.weight");
    ggml_tensor* n3b = W("norm3.bias");
    if (n3w)
        xn = ggml_mul(ctx, xn, n3w);
    if (n3b)
        xn = ggml_add(ctx, xn, n3b);

    // FF up: Linear(C → 4C) + GELU (not GEGLU — decoder uses act_fn="gelu")
    ggml_tensor* ff_up = mul_mat_hp(ctx, W("ff.up.weight"), xn);
    ggml_tensor* ff_up_b = W("ff.up.bias");
    if (ff_up_b)
        ff_up = ggml_add(ctx, ff_up, ff_up_b);
    ff_up = ggml_gelu(ctx, ff_up);

    // FF down: Linear(4C → C)
    ggml_tensor* ff_out = mul_mat_hp(ctx, W("ff.down.weight"), ff_up);
    ggml_tensor* ff_down_b = W("ff.down.bias");
    if (ff_down_b)
        ff_out = ggml_add(ctx, ff_out, ff_down_b);

    xt = ggml_add(ctx, residual, ff_out);

    // Transpose back to (C, T)
    return ggml_cont(ctx, ggml_transpose(ctx, xt));
}

// ── Batch=2 UNet helpers (cond + uncond in one graph) ───────────────────────
//
// Tensors are 3D: (T, C, 2) where ne[2]=2 is the batch axis.
// batch=0 = conditioned pass, batch=1 = unconditioned pass.
// All ggml_mul_mat operations handle ne[2] as an outer batch dim natively,
// so attention GEMMs (≈90% of UNet compute) run as batch=2 Metal dispatches.
// Convolutions cannot easily be batched (ggml_conv_1d does not guarantee ne[2]
// support), so causal_conv1d_b2 slices, runs two 2-D convs, and stacks.

// Causal conv1d for batch=2 input: slice each batch item, run 2D conv, concat.
static ggml_tensor* causal_conv1d_b2(ggml_context* ctx, ggml_tensor* x, // (T, C_in, 2)
                                     ggml_tensor* weight, ggml_tensor* bias) {
    int T = (int)x->ne[0];
    int C_in = (int)x->ne[1];
    // Contiguous 2D views of each batch slice.
    ggml_tensor* x0 = ggml_view_2d(ctx, x, T, C_in, x->nb[1], 0);
    ggml_tensor* x1 = ggml_view_2d(ctx, x, T, C_in, x->nb[1], x->nb[2]);
    ggml_tensor* y0 = causal_conv1d(ctx, x0, weight, bias); // (T, C_out)
    ggml_tensor* y1 = causal_conv1d(ctx, x1, weight, bias); // (T, C_out)
    int T_out = (int)y0->ne[0];
    int C_out = (int)y0->ne[1];
    y0 = ggml_reshape_3d(ctx, y0, T_out, C_out, 1);
    y1 = ggml_reshape_3d(ctx, y1, T_out, C_out, 1);
    return ggml_concat(ctx, y0, y1, 2); // (T_out, C_out, 2)
}

// CausalBlock1D for batch=2. Skips the per-call debug probing machinery.
static ggml_tensor* causal_block1d_b2(ggml_context* ctx, ggml_tensor* x, // (T, C_in, 2)
                                      ggml_tensor* conv_w, ggml_tensor* conv_b, ggml_tensor* ln_w, ggml_tensor* ln_b,
                                      bool cpu) {
    x = causal_conv1d_b2(ctx, x, conv_w, conv_b); // (T, C_out, 2)
    x = ggml_cont(ctx, ggml_transpose(ctx, x));   // (C_out, T, 2)
    x = ggml_norm(ctx, x, 1e-5f);                 // norm over C_out for each (T, batch)
    if (ln_w)
        x = ggml_mul(ctx, x, ln_w); // (C_out,) broadcasts ✓
    if (ln_b)
        x = ggml_add(ctx, x, ln_b);
    x = ggml_cont(ctx, ggml_transpose(ctx, x)); // (T, C_out, 2)
    x = s3gen_mish(ctx, x, cpu);
    return x;
}

// CausalResnetBlock1D for batch=2.
// t_emb is (1024,) — same time step for both passes, broadcast to both.
static ggml_tensor* causal_resnet_block_b2(ggml_context* ctx, ggml_tensor* x, ggml_tensor* t_emb,
                                           chatterbox_s3gen_context* c, const char* prefix, ggml_tensor* /*mask*/) {
    char key[64];
    auto W = [&](const char* suffix) -> ggml_tensor* {
        std::snprintf(key, sizeof(key), "%s.%s", prefix, suffix);
        return core_gguf::try_get(c->tensors, key);
    };

    ggml_tensor* residual = x; // (T, C_in, 2)

    x = causal_block1d_b2(ctx, x, W("b1.0.weight"), W("b1.0.bias"), W("b1.2.weight"), W("b1.2.bias"), !c->unet_on_gpu);

    // Time MLP — same t_emb for both passes (identical time step); broadcast to all T and both batch items.
    ggml_tensor* t_proj_in = s3gen_mish(ctx, t_emb, !c->unet_on_gpu);    // (1024,)
    ggml_tensor* t_proj = mul_mat_hp(ctx, W("mlp.1.weight"), t_proj_in); // (C_out,)
    ggml_tensor* t_b = W("mlp.1.bias");
    if (t_b)
        t_proj = ggml_add(ctx, t_proj, t_b);
    t_proj = ggml_reshape_2d(ctx, t_proj, 1, (int)t_proj->ne[0]); // (1, C_out) broadcasts over (T, C_out, 2)
    x = ggml_add(ctx, x, t_proj);

    x = causal_block1d_b2(ctx, x, W("b2.0.weight"), W("b2.0.bias"), W("b2.2.weight"), W("b2.2.bias"), !c->unet_on_gpu);

    ggml_tensor* rc_w = W("rc.weight");
    if (rc_w) {
        ggml_tensor* rc_b = W("rc.bias");
        if (rc_w->ne[0] == 1) {
            // k=1 pointwise: use mul_mat so batch dim flows naturally.
            ggml_tensor* rc_w_2d = ggml_reshape_2d(ctx, rc_w, rc_w->ne[1], rc_w->ne[2]); // (C_in, C_out)
            ggml_tensor* res_T = ggml_cont(ctx, ggml_transpose(ctx, residual));          // (C_in, T, 2)
            residual = mul_mat_hp(ctx, rc_w_2d, res_T);               // (C_out, T, 2) — batch=2 supported
            residual = ggml_cont(ctx, ggml_transpose(ctx, residual)); // (T, C_out, 2)
            if (rc_b) {
                ggml_tensor* rb2d = ggml_reshape_2d(ctx, rc_b, 1, (int)rc_b->ne[0]);
                residual = ggml_add(ctx, residual, rb2d);
            }
        } else {
            // k>1 conv: slice and stack.
            residual = causal_conv1d_b2(ctx, residual, rc_w, rc_b);
        }
    }

    return ggml_add(ctx, x, residual);
}

// BasicTransformerBlock for batch=2.
// Key change: Q/K/V are reshaped to 4D (hd, nh, T, B) and permuted to (hd, T, nh, B)
// so flash_attn_ext sees them as (D, N, H, B) — its standard batched layout.
static ggml_tensor* basic_transformer_block_b2(ggml_context* ctx, ggml_tensor* x, // (T, C, 2)
                                               chatterbox_s3gen_context* c, const char* prefix,
                                               ggml_tensor* /*attn_mask*/, int n_heads, int head_dim) {
    char key[64];
    auto W = [&](const char* suffix) -> ggml_tensor* {
        std::snprintf(key, sizeof(key), "%s.%s", prefix, suffix);
        return core_gguf::try_get(c->tensors, key);
    };

    int TT = (int)x->ne[0]; // T_mel
    int B = (int)x->ne[2];  // batch size (2)

    ggml_tensor* xt = ggml_cont(ctx, ggml_transpose(ctx, x)); // (C, T, 2)

    // norm1 → self-attention
    ggml_tensor* residual = xt;
    ggml_tensor* xn = ggml_norm(ctx, xt, 1e-5f); // (C, T, 2) — norms over ne[0]=C ✓
    ggml_tensor* n1w = W("norm1.weight");
    ggml_tensor* n1b = W("norm1.bias");
    if (n1w)
        xn = ggml_mul(ctx, xn, n1w); // (C,) broadcasts ✓
    if (n1b)
        xn = ggml_add(ctx, xn, n1b);

    int proj_dim = n_heads * head_dim;                         // 512
    ggml_tensor* Q = mul_mat_hp(ctx, W("attn1.q.weight"), xn); // (proj_dim, T, 2)
    ggml_tensor* K = mul_mat_hp(ctx, W("attn1.k.weight"), xn);
    ggml_tensor* V = mul_mat_hp(ctx, W("attn1.v.weight"), xn);

    // Reshape to 4D: (hd, nh, T, B) then permute to (hd, T, nh, B) for flash_attn (D, N, H, B).
    Q = ggml_reshape_4d(ctx, Q, head_dim, n_heads, TT, B);
    K = ggml_reshape_4d(ctx, K, head_dim, n_heads, TT, B);
    V = ggml_reshape_4d(ctx, V, head_dim, n_heads, TT, B);

    Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3)); // (hd, T, nh, B)
    K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
    V = ggml_cont(ctx, ggml_permute(ctx, V, 0, 2, 1, 3));

    float scale = 1.0f / std::sqrt((float)head_dim);
    ggml_tensor* attn = ggml_flash_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f);
    // attn: (hd, T, nh, B)

    attn = ggml_reshape_3d(ctx, attn, proj_dim, TT, B); // (proj_dim, T, 2)
    attn = mul_mat_hp(ctx, W("attn1.o.weight"), attn);  // (proj_dim, T, 2) — batch flows ✓
    ggml_tensor* o_b = W("attn1.o.bias");
    if (o_b)
        attn = ggml_add(ctx, attn, o_b); // (proj_dim,) broadcasts ✓

    xt = ggml_add(ctx, residual, attn);

    // norm3 → FF (GELU up/down)
    residual = xt;
    xn = ggml_norm(ctx, xt, 1e-5f);
    if (W("norm3.weight"))
        xn = ggml_mul(ctx, xn, W("norm3.weight"));
    if (W("norm3.bias"))
        xn = ggml_add(ctx, xn, W("norm3.bias"));

    ggml_tensor* ff_up = mul_mat_hp(ctx, W("ff.up.weight"), xn); // (4C, T, 2)
    if (W("ff.up.bias"))
        ff_up = ggml_add(ctx, ff_up, W("ff.up.bias"));
    ff_up = ggml_gelu(ctx, ff_up);

    ggml_tensor* ff_out = mul_mat_hp(ctx, W("ff.down.weight"), ff_up); // (C, T, 2)
    if (W("ff.down.bias"))
        ff_out = ggml_add(ctx, ff_out, W("ff.down.bias"));

    xt = ggml_add(ctx, residual, ff_out);
    return ggml_cont(ctx, ggml_transpose(ctx, xt)); // (T, C, 2)
}

// Build the UNet1D denoiser graph for cond + uncond in one Metal pass (CFG).
// x_in: (T, 320, 2) where batch=0=conditioned, batch=1=unconditioned
// t_emb: (1024,) — same time step for both
// Returns: (T, 80, 2) velocity predictions — read back as [cond | uncond]
// When `meta_keep` is non-null the graph is built into that persistent meta
// buffer (not the shared c->compute_meta) and ctx0 is returned via *ctx_keep
// instead of being freed, so the graph object survives for reuse across CFM
// steps under the raw-gallocr path (§208). Default (both null) = the legacy
// behaviour: build into c->compute_meta, free ctx0, return the graph (the meta
// buffer is caller-owned so the graph data survives the ggml_free).
static ggml_cgraph* build_graph_unet1d_b2(chatterbox_s3gen_context* c, int T_mel,
                                          std::vector<uint8_t>* meta_keep = nullptr,
                                          ggml_context** ctx_keep = nullptr) {
    std::vector<uint8_t>& meta = meta_keep ? *meta_keep : c->compute_meta;
    ggml_init_params ip = {meta.size(), meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 32768, false);

    ggml_tensor* x_in = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, T_mel, 320, 2);
    ggml_set_name(x_in, "unet_input_b2");
    ggml_set_input(x_in);

    ggml_tensor* t_emb = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1024);
    ggml_set_name(t_emb, "time_emb");
    ggml_set_input(t_emb);

    ggml_tensor* mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, T_mel, 1);
    ggml_set_name(mask, "mask");
    ggml_set_input(mask);

    ggml_tensor* x = x_in;
    ggml_tensor* hidden = nullptr;

    // ---- Down block ----
    {
        x = causal_resnet_block_b2(ctx0, x, t_emb, c, "s3.fd.db.0.0", mask);
        for (int j = 0; j < 4; j++) {
            char prefix[48];
            std::snprintf(prefix, sizeof(prefix), "s3.fd.db.0.1.%d", j);
            x = basic_transformer_block_b2(ctx0, x, c, prefix, nullptr, 8, 64);
        }
        hidden = x; // save for skip connection
        ggml_tensor* ds_w = T(c, "s3.fd.db.0.2.weight");
        ggml_tensor* ds_b = T(c, "s3.fd.db.0.2.bias");
        if (ds_w)
            x = causal_conv1d_b2(ctx0, x, ds_w, ds_b);
    }

    // ---- Mid blocks (12) ----
    for (int i = 0; i < 12; i++) {
        char prefix[48];
        std::snprintf(prefix, sizeof(prefix), "s3.fd.mb.%d.0", i);
        x = causal_resnet_block_b2(ctx0, x, t_emb, c, prefix, mask);
        for (int j = 0; j < 4; j++) {
            char tb_prefix[48];
            std::snprintf(tb_prefix, sizeof(tb_prefix), "s3.fd.mb.%d.1.%d", i, j);
            x = basic_transformer_block_b2(ctx0, x, c, tb_prefix, nullptr, 8, 64);
        }
    }

    // ---- Up block ----
    {
        if (hidden) {
            int T_x = (int)x->ne[0];
            int T_h = (int)hidden->ne[0];
            if (T_x < T_h) {
                hidden = ggml_view_3d(ctx0, hidden, T_x, (int)hidden->ne[1], 2, hidden->nb[1], hidden->nb[2], 0);
                hidden = ggml_cont(ctx0, hidden);
            }
            x = ggml_concat(ctx0, x, hidden, 1); // concat along C dim → (T, 2C, 2)
        }
        x = causal_resnet_block_b2(ctx0, x, t_emb, c, "s3.fd.ub.0.0", mask);
        for (int j = 0; j < 4; j++) {
            char prefix[48];
            std::snprintf(prefix, sizeof(prefix), "s3.fd.ub.0.1.%d", j);
            x = basic_transformer_block_b2(ctx0, x, c, prefix, nullptr, 8, 64);
        }
        ggml_tensor* us_w = T(c, "s3.fd.ub.0.2.weight");
        ggml_tensor* us_b = T(c, "s3.fd.ub.0.2.bias");
        if (us_w)
            x = causal_conv1d_b2(ctx0, x, us_w, us_b);
    }

    // ---- Final block ----
    {
        ggml_tensor* fb_w = T(c, "s3.fd.fb.block.0.weight");
        ggml_tensor* fb_b = T(c, "s3.fd.fb.block.0.bias");
        ggml_tensor* fb_ln_w = T(c, "s3.fd.fb.block.2.weight");
        ggml_tensor* fb_ln_b = T(c, "s3.fd.fb.block.2.bias");
        if (fb_w)
            x = causal_block1d_b2(ctx0, x, fb_w, fb_b, fb_ln_w, fb_ln_b, !c->unet_on_gpu);
        if (mask)
            x = ggml_mul(ctx0, x, mask); // (T, 1) broadcasts ✓

        // Final projection: k=1 conv → use mul_mat to handle batch=2 correctly.
        ggml_tensor* fp_w = T(c, "s3.fd.fp.weight"); // (1, C_in, 80)
        ggml_tensor* fp_b = T(c, "s3.fd.fp.bias");
        if (fp_w) {
            ggml_tensor* fp_w_2d = ggml_reshape_2d(ctx0, fp_w, fp_w->ne[1], fp_w->ne[2]); // (C_in, 80)
            x = ggml_cont(ctx0, ggml_transpose(ctx0, x));                                 // (C_in, T, 2)
            x = mul_mat_hp(ctx0, fp_w_2d, x);                                             // (80, T, 2)
            x = ggml_cont(ctx0, ggml_transpose(ctx0, x));                                 // (T, 80, 2)
            if (fp_b) {
                ggml_tensor* b2d = ggml_reshape_2d(ctx0, fp_b, 1, (int)fp_b->ne[0]);
                x = ggml_add(ctx0, x, b2d);
            }
        }
    }

    if (mask)
        x = ggml_mul(ctx0, x, mask); // (T, 1) broadcasts over (T, 80, 2) ✓
    ggml_set_name(x, "denoiser_out_b2");
    // Mark the terminal node as a graph output so the gallocr keeps its buffer
    // live for the per-step tensor_get read (no-op for the legacy sched path —
    // it reads the same tensor by name and the flag does not change numerics).
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    if (ctx_keep) {
        *ctx_keep = ctx0; // caller owns ctx0 (cached gallocr path) — do not free
    } else {
        ggml_free(ctx0);
    }
    return gf;
}

// Build the full UNet1D denoiser graph for one CFM step.
// x_in: (320, T) = concat[x(80), mu(80), spks(80), cond(80)]
// t_emb: (1024,) time embedding
// Returns: (80, T) velocity prediction
static ggml_cgraph* build_graph_unet1d(chatterbox_s3gen_context* c, int T_mel) {
    ggml_init_params ip = {c->compute_meta.size(), c->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 32768, false);

    // Inputs
    ggml_tensor* x_in = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, T_mel, 320);
    ggml_set_name(x_in, "unet_input");
    ggml_set_input(x_in);

    ggml_tensor* t_emb = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1024);
    ggml_set_name(t_emb, "time_emb");
    ggml_set_input(t_emb);

    ggml_tensor* mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, T_mel, 1);
    ggml_set_name(mask, "mask");
    ggml_set_input(mask);

    ggml_tensor* x = x_in;

    // PLAN #83 r9 follow-up #5: snapshot unet_input via a dup at graph start
    // so we can dump what the GPU actually sees (post-compute readback)
    // and compare to host-side unet_input. Gated on env so production
    // doesn't pay the dup cost.
    if (std::getenv("CRISPASR_S3GEN_UNET_PROBE_INPUT_SNAPSHOT") != nullptr) {
        ggml_tensor* snap = ggml_dup(ctx0, x);
        ggml_set_name(snap, "dump_unet_input_snapshot");
        ggml_set_output(snap);
        ggml_build_forward_expand(gf, snap);
    }

    // ---- Down blocks (1 block) ----
    const bool dump_unet = std::getenv("CRISPASR_S3GEN_DUMP_UNET") != nullptr;
    // PLAN #83 r9 bisect: CRISPASR_S3GEN_UNET_PRESERVE_INTERMEDIATES=1
    // forces ggml_set_output on per-block intermediates. Disables
    // ggml-alloc in-place buffer reuse for those tensors.
    // PRESERVE_INTERMEDIATES alone marks only block outputs (~14
    // tensors). DUMP_UNET marks every per-resnet/transformer dump
    // point (62) for the diff-bisect.
    const bool preserve_intermediates = std::getenv("CRISPASR_S3GEN_UNET_PRESERVE_INTERMEDIATES") != nullptr;
    // CRISPASR_S3GEN_DUMP_UNET_NO_AUTO_MARK lets DUMP_UNET dump only the
    // tensors that other MARK_* knobs (or PRESERVE_INTERMEDIATES) have kept
    // live. Useful for narrowing which marks cause the Metal NaN — without
    // this, DUMP_UNET implicitly marks all 62 dump points and triggers it.
    const bool dump_unet_auto_mark = dump_unet && std::getenv("CRISPASR_S3GEN_DUMP_UNET_NO_AUTO_MARK") == nullptr;
    const bool mark_output_all = dump_unet_auto_mark; // every dump point
    // PLAN #83 r9 sub-bisect (May 2026 session): the 17 extra marks DUMP_UNET adds
    // on top of PRESERVE_INTERMEDIATES tip smoke into NaN. Split everything into
    // 5 groups gated independently to find the minimum trigger set.
    const bool mark_db_resnet = mark_output_all || std::getenv("CRISPASR_S3GEN_UNET_MARK_DB_RESNET") != nullptr;
    const bool mark_db_tb = mark_output_all || std::getenv("CRISPASR_S3GEN_UNET_MARK_DB_TB") != nullptr;
    const bool mark_mb_resnet = mark_output_all || std::getenv("CRISPASR_S3GEN_UNET_MARK_MB_RESNET") != nullptr;
    const bool mark_db_out =
        mark_output_all || preserve_intermediates || std::getenv("CRISPASR_S3GEN_UNET_MARK_DB_OUT") != nullptr;
    const bool mark_mb_out =
        mark_output_all || preserve_intermediates || std::getenv("CRISPASR_S3GEN_UNET_MARK_MB_OUT") != nullptr;
    // PLAN #83 r9 sub-bisect: how many / which of the 12 mb_*_out marks tips
    // into NaN when combined with MARK_DB_RESNET. MAX takes priority over INDEX.
    int mb_out_max = -1;
    int mb_out_index = -1;
    if (const char* env = std::getenv("CRISPASR_S3GEN_UNET_MARK_MB_OUT_MAX")) {
        mb_out_max = std::atoi(env);
    }
    if (const char* env = std::getenv("CRISPASR_S3GEN_UNET_MARK_MB_OUT_INDEX")) {
        mb_out_index = std::atoi(env);
    }
    auto should_mark_mb_out = [&](int i) -> bool {
        if (mb_out_max >= 0)
            return i < mb_out_max;
        if (mb_out_index >= 0)
            return i == mb_out_index;
        return mark_mb_out;
    };
    ggml_tensor* hidden = nullptr;
    {
        x = causal_resnet_block(ctx0, x, t_emb, c, "s3.fd.db.0.0", mask);
        ggml_set_name(x, "dump_db_resnet");
        if (mark_db_resnet)
            ggml_set_output(x);
        // 4 transformer blocks
        for (int j = 0; j < 4; j++) {
            char prefix[48];
            std::snprintf(prefix, sizeof(prefix), "s3.fd.db.0.1.%d", j);
            x = basic_transformer_block(ctx0, x, c, prefix, nullptr, 8, 64);
            char dump_name[32];
            std::snprintf(dump_name, sizeof(dump_name), "dump_db_tb_%d", j);
            ggml_set_name(x, dump_name);
            if (mark_db_tb)
                ggml_set_output(x);
        }
        hidden = x; // save for skip connection
        // Downsample: CausalConv1d(k=3) — halves T
        ggml_tensor* ds_w = T(c, "s3.fd.db.0.2.weight");
        ggml_tensor* ds_b = T(c, "s3.fd.db.0.2.bias");
        if (ds_w)
            x = causal_conv1d(ctx0, x, ds_w, ds_b);
        ggml_set_name(x, "dump_db_out");
        if (mark_db_out)
            ggml_set_output(x);
        // Note: the Python code uses Downsample1D which actually halves T
        // For CausalConv1d with stride=1, T stays the same
        // The actual downsample uses mask[:, :, ::2] to halve
        // For now keep T unchanged — TODO: proper stride-2 downsample
    }

    // ---- Mid blocks (12 blocks) ----
    for (int i = 0; i < 12; i++) {
        char prefix[48];
        std::snprintf(prefix, sizeof(prefix), "s3.fd.mb.%d.0", i);
        x = causal_resnet_block(ctx0, x, t_emb, c, prefix, mask);
        char dump_resnet[32];
        std::snprintf(dump_resnet, sizeof(dump_resnet), "dump_mb_%d_resnet", i);
        ggml_set_name(x, dump_resnet);
        if (mark_mb_resnet)
            ggml_set_output(x);

        for (int j = 0; j < 4; j++) {
            char tb_prefix[48];
            std::snprintf(tb_prefix, sizeof(tb_prefix), "s3.fd.mb.%d.1.%d", i, j);
            x = basic_transformer_block(ctx0, x, c, tb_prefix, nullptr, 8, 64);
        }
        char dump_block[32];
        std::snprintf(dump_block, sizeof(dump_block), "dump_mb_%d_out", i);
        ggml_set_name(x, dump_block);
        if (should_mark_mb_out(i))
            ggml_set_output(x);
    }

    // ---- Up blocks (1 block) ----
    {
        // Skip connection: concat with hidden from down block
        if (hidden) {
            // x and hidden should be same size — crop if needed
            int T_x = (int)x->ne[0];
            int T_h = (int)hidden->ne[0];
            if (T_x < T_h) {
                hidden = ggml_view_2d(ctx0, hidden, T_x, (int)hidden->ne[1], hidden->nb[1], 0);
            }
            x = ggml_concat(ctx0, x, hidden, 1); // concat along channel dim
        }

        x = causal_resnet_block(ctx0, x, t_emb, c, "s3.fd.ub.0.0", mask);

        for (int j = 0; j < 4; j++) {
            char prefix[48];
            std::snprintf(prefix, sizeof(prefix), "s3.fd.ub.0.1.%d", j);
            x = basic_transformer_block(ctx0, x, c, prefix, nullptr, 8, 64);
        }

        // Upsample: CausalConv1d(k=3)
        ggml_tensor* us_w = T(c, "s3.fd.ub.0.2.weight");
        ggml_tensor* us_b = T(c, "s3.fd.ub.0.2.bias");
        if (us_w)
            x = causal_conv1d(ctx0, x, us_w, us_b);
    }

    // ---- Final block + projection ----
    {
        ggml_tensor* fb_w = T(c, "s3.fd.fb.block.0.weight");
        ggml_tensor* fb_b = T(c, "s3.fd.fb.block.0.bias");
        ggml_tensor* fb_ln_w = T(c, "s3.fd.fb.block.2.weight");
        ggml_tensor* fb_ln_b = T(c, "s3.fd.fb.block.2.bias");
        if (fb_w)
            x = causal_block1d(ctx0, x, fb_w, fb_b, fb_ln_w, fb_ln_b, !c->unet_on_gpu);
        if (mask)
            x = ggml_mul(ctx0, x, mask);

        // Final projection: Conv1d(256→80, k=1)
        ggml_tensor* fp_w = T(c, "s3.fd.fp.weight");
        ggml_tensor* fp_b = T(c, "s3.fd.fp.bias");
        if (fp_w) {
            x = ggml_conv_1d(ctx0, fp_w, x, 1, 0, 1);
            if (fp_b)
                x = ggml_add(ctx0, x, ggml_reshape_2d(ctx0, fp_b, 1, (int)fp_b->ne[0]));
        }
    }

    if (mask)
        x = ggml_mul(ctx0, x, mask);
    ggml_set_name(x, "denoiser_out");
    // PLAN #83 r9 follow-up #5: env-gated dump of denoiser_out via a
    // dup-named tensor so the existing DUMP_UNET filter picks it up.
    if (std::getenv("CRISPASR_S3GEN_UNET_PROBE_DENOISER_OUT") != nullptr) {
        ggml_tensor* dump_x = ggml_dup(ctx0, x);
        ggml_set_name(dump_x, "dump_denoiser_out");
        ggml_set_output(dump_x);
        ggml_build_forward_expand(gf, dump_x);
    }
    ggml_build_forward_expand(gf, x);
    ggml_free(ctx0);
    return gf;
}

// ── CFM Euler solver with UNet1D denoiser ───────────────────────

static std::vector<float> cfm_euler_solve(chatterbox_s3gen_context* c,
                                          const std::vector<float>& mu,      // (80, T) encoder output (channel-first)
                                          const std::vector<float>& cond,    // (80, T) conditioning mel (channel-first)
                                          const std::vector<float>& spk_emb, // (80,) projected speaker embedding
                                          const float* init_noise_cf,        // (80, T) full initial noise or null
                                          int T_mel, int n_steps, float cfg_rate, bool meanflow = false,
                                          bool dump_stages = false) {
    // Generate time schedule
    std::vector<float> t_span(n_steps + 1);
    for (int i = 0; i <= n_steps; i++) {
        float t = (float)i / (float)n_steps;
        if (!meanflow) {
            t_span[i] = 1.0f - std::cos(t * 0.5f * (float)M_PI); // cosine schedule
        } else {
            t_span[i] = t; // linear schedule for meanflow
        }
    }

    // Start from noise
    std::vector<float> x(80 * T_mel);
    if (init_noise_cf) {
        std::memcpy(x.data(), init_noise_cf, x.size() * sizeof(float));
    } else {
        fill_gaussian_noise(x.data(), (int)x.size(), c->noise_rng);
    }

    // Prepare mask (all ones)
    std::vector<float> mask_data(T_mel, 1.0f);

    // Pre-compute time embeddings for all steps before the Euler loop to avoid
    // 20× repeated Metal→CPU weight reads (1024×320 + 1024×1024 per call).
    // For meanflow we also pre-compute r embeddings and the mixer output.
    auto compute_time_emb = [&](float t) -> std::vector<float> {
        std::vector<float> emb = sinusoidal_embedding(t, 320);
        ggml_tensor* tm1_w = T(c, "s3.fd.tm.linear_1.weight");
        ggml_tensor* tm1_b = T(c, "s3.fd.tm.linear_1.bias");
        ggml_tensor* tm2_w = T(c, "s3.fd.tm.linear_2.weight");
        ggml_tensor* tm2_b = T(c, "s3.fd.tm.linear_2.bias");
        if (!tm1_w || !tm2_w)
            return emb;
        std::vector<float> w1(1024 * 320), b1(1024, 0.0f);
        std::vector<float> w2(1024 * 1024), b2(1024, 0.0f);
        tensor_get_f32(tm1_w, w1.data(), 0, w1.size());
        if (tm1_b)
            tensor_get_f32(tm1_b, b1.data(), 0, b1.size());
        tensor_get_f32(tm2_w, w2.data(), 0, w2.size());
        if (tm2_b)
            tensor_get_f32(tm2_b, b2.data(), 0, b2.size());
        std::vector<float> h1(1024);
        for (int i = 0; i < 1024; i++) {
            float sum = b1[i];
            for (int j = 0; j < 320; j++)
                sum += w1[i * 320 + j] * emb[j];
            float sig = 1.0f / (1.0f + std::exp(-sum));
            h1[i] = sum * sig;
        }
        emb.resize(1024);
        for (int i = 0; i < 1024; i++) {
            float sum = b2[i];
            for (int j = 0; j < 1024; j++)
                sum += w2[i * 1024 + j] * h1[j];
            emb[i] = sum;
        }
        return emb;
    };
    // t_embs[step] = time embedding for t_span[step]; for meanflow also r_embs + mixed
    std::vector<std::vector<float>> t_embs(n_steps);
    std::vector<std::vector<float>> r_embs(meanflow ? n_steps : 0);
    std::vector<std::vector<float>> mixed_embs(meanflow ? n_steps : 0);
    // Load mixer weights once (meanflow only)
    std::vector<float> tmx_w_data;
    ggml_tensor* tmx_w_ptr = meanflow ? T(c, "s3.fd.tmx.weight") : nullptr;
    if (tmx_w_ptr) {
        tmx_w_data.resize(1024 * 2048);
        tensor_get_f32(tmx_w_ptr, tmx_w_data.data(), 0, tmx_w_data.size());
    }
    for (int step = 0; step < n_steps; step++) {
        t_embs[step] = compute_time_emb(t_span[step]);
        if (meanflow) {
            r_embs[step] = compute_time_emb(t_span[step + 1]);
            std::vector<float> concat(2048);
            std::memcpy(concat.data(), t_embs[step].data(), 1024 * sizeof(float));
            std::memcpy(concat.data() + 1024, r_embs[step].data(), 1024 * sizeof(float));
            mixed_embs[step].resize(1024, 0.0f);
            if (!tmx_w_data.empty()) {
                for (int i = 0; i < 1024; i++) {
                    float sum = 0.0f;
                    for (int j = 0; j < 2048; j++)
                        sum += tmx_w_data[i * 2048 + j] * concat[j];
                    mixed_embs[step][i] = sum;
                }
            }
        }
    }

    // When cfg_rate > 0 and not meanflow we run two UNet passes per step (cond + uncond).
    // The batch=2 graph fuses both into one Metal dispatch so attention GEMMs (≈90% of
    // compute) run as batched matmuls rather than two sequential single-batch calls.
    // Opt out with CRISPASR_S3GEN_UNET_CFG_SINGLE=1 to force the old sequential path.
    // Interval-CFG (opt-in, APPROXIMATE — mirrors OMNIVOICE_CFG_INTERVAL): recompute
    // the uncond UNet pass only every K CFM Euler steps and reuse the cached uncond
    // velocity in between; the cond pass stays fresh every step; the first and last
    // step always recompute. K>1 forces the SEQUENTIAL single-UNet path (the batched
    // B2 graph fuses cond+uncond in one dispatch, so there is nothing to skip), then
    // skips the uncond pass. Only active when K>1 && cfg_rate>0 && !meanflow, so at the
    // default the batched B2 path below is byte-for-byte unchanged (K=1 = exact).
    // Gated CRISPASR_S3GEN_CFG_INTERVAL.
    const int cfg_interval = [] {
        const char* e = std::getenv("CRISPASR_S3GEN_CFG_INTERVAL");
        const int k = e ? std::atoi(e) : 1;
        return k < 1 ? 1 : k;
    }();
    const bool cfg_interval_on = cfg_interval > 1 && cfg_rate > 0.0f && !meanflow;
    std::vector<float> v_uncond_cache; // last computed uncond velocity; reused between recomputes
    if (cfg_interval_on && c->verbosity >= 1)
        fprintf(stderr, "s3gen: interval-CFG K=%d (uncond UNet pass recomputed every %d steps; first+last always)\n",
                cfg_interval, cfg_interval);

    // B2 fuses cond+uncond; interval needs the standalone uncond pass to skip → force single.
    const bool use_cfg_b2 =
        (cfg_rate > 0.0f && !meanflow) && !std::getenv("CRISPASR_S3GEN_UNET_CFG_SINGLE") && !cfg_interval_on;

    // Reusable input buffer for batch=2: (T, 320, 2) — cond in batch 0, uncond in batch 1.
    std::vector<float> b2_input(use_cfg_b2 ? T_mel * 320 * 2 : 0, 0.0f);

    // Euler ODE steps
    for (int step = 0; step < n_steps; step++) {
        float t_val = t_span[step];
        float r_val = t_span[step + 1];
        float dt = r_val - t_val;

        // Time embedding — pre-computed; same for both cond and uncond passes.
        const std::vector<float>& t_sin = meanflow ? mixed_embs[step] : t_embs[step];

        // Build conditioned input: [x, mu, spks, cond] concatenated along channels.
        // ggml layout: ne=(T_mel, 320), data[ch * T_mel + t].
        std::vector<float> unet_input(T_mel * 320, 0.0f);
        for (int ch = 0; ch < 80; ch++) {
            for (int t = 0; t < T_mel; t++) {
                unet_input[(ch + 0) * T_mel + t] = x[ch * T_mel + t];
                unet_input[(ch + 80) * T_mel + t] = mu[ch * T_mel + t];
                unet_input[(ch + 160) * T_mel + t] = spk_emb[ch];
                unet_input[(ch + 240) * T_mel + t] = cond[ch * T_mel + t];
            }
        }

        // ── Batch=2 CFG path ──────────────────────────────────────────────────
        if (use_cfg_b2) {
            // Stack cond (batch 0) and uncond (batch 1) into b2_input.
            // Uncond input: [x, 0, 0, 0] — channels 80..319 remain zero.
            std::memcpy(b2_input.data(), unet_input.data(), T_mel * 320 * sizeof(float));
            for (int ch = 0; ch < 80; ch++)
                for (int t = 0; t < T_mel; t++)
                    b2_input[T_mel * 320 + ch * T_mel + t] = x[ch * T_mel + t];
            // channels 80..319 of uncond stay zero — b2_input was zero-init'd above
            // and zeroed out each step (only the x-channels are non-zero for uncond).
            // Faster: just zero the uncond non-x region explicitly.
            std::fill(b2_input.begin() + T_mel * 320 + 80 * T_mel, b2_input.begin() + T_mel * 320 * 2, 0.0f);

            ggml_cgraph* gf_b2 = nullptr;
            if (c->unet_gallocr_active) {
                // ── §208: single-all-GPU raw-gallocr cached path ──────────────
                // Build + allocate the b2 graph once per T_mel and reuse it across
                // all Euler steps. Unlike ggml_backend_sched_alloc_graph (which
                // mutates the graph by inserting split-copy nodes and leaves stale
                // backend_buffer pointers — SIGSEGV on reuse, the §207 finding),
                // ggml_gallocr_alloc_graph does NOT mutate the graph, so the same
                // object can be re-fed and re-computed every step. The CFM weights
                // are GPU-resident (F16-dequant on Metal) and reached via c->tensors.
                if (!c->unet_cached_gf || c->unet_cached_T != T_mel) {
                    if (c->unet_cached_ctx) {
                        ggml_free(c->unet_cached_ctx);
                        c->unet_cached_ctx = nullptr;
                        c->unet_cached_gf = nullptr;
                    }
                    if (c->unet_galloc) {
                        ggml_gallocr_free(c->unet_galloc);
                        c->unet_galloc = nullptr;
                    }
                    c->unet_cache_meta.resize(c->compute_meta.size());
                    ggml_context* keep = nullptr;
                    c->unet_cached_gf = build_graph_unet1d_b2(c, T_mel, &c->unet_cache_meta, &keep);
                    c->unet_cached_ctx = keep;
                    c->unet_cached_T = T_mel;
                    c->unet_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
                    if (!c->unet_galloc || !ggml_gallocr_alloc_graph(c->unet_galloc, c->unet_cached_gf)) {
                        fprintf(stderr, "s3gen: UNet1D b2 gallocr alloc failed\n");
                        break;
                    }
                    if (c->verbosity >= 1)
                        fprintf(stderr, "s3gen: [unet-b2 gallocr] built+allocated graph T_mel=%d n_nodes=%d\n", T_mel,
                                ggml_graph_n_nodes(c->unet_cached_gf));
                }
                gf_b2 = c->unet_cached_gf;

                ggml_backend_tensor_set(ggml_graph_get_tensor(gf_b2, "unet_input_b2"), b2_input.data(), 0,
                                        b2_input.size() * sizeof(float));
                ggml_backend_tensor_set(ggml_graph_get_tensor(gf_b2, "time_emb"), t_sin.data(), 0,
                                        t_sin.size() * sizeof(float));
                ggml_backend_tensor_set(ggml_graph_get_tensor(gf_b2, "mask"), mask_data.data(), 0,
                                        mask_data.size() * sizeof(float));

                if (ggml_backend_graph_compute(c->backend, gf_b2) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "s3gen: UNet1D b2 gallocr compute failed\n");
                    break;
                }
            } else {
                // ── Legacy ggml_backend_sched path (default) ──────────────────
                // Rebuild graph each step (sched mutates it on alloc; not reusable).
                const bool bench_alloc = crispasr_env::get("CRISPASR_CHATTERBOX_BENCH") != nullptr;
                int64_t t_alloc0 = bench_alloc ? ggml_time_us() : 0;
                gf_b2 = build_graph_unet1d_b2(c, T_mel);
                ggml_backend_sched_reset(c->sched);
                s3gen_maybe_pin_graph_to_cpu(c, gf_b2, s3gen_subgraph::unet);
                if (!ggml_backend_sched_alloc_graph(c->sched, gf_b2)) {
                    fprintf(stderr, "s3gen: failed to alloc UNet1D b2 graph\n");
                    break;
                }
                if (bench_alloc) {
                    // §208: host-side build+sched-alloc cost — the work the gallocr
                    // cached path eliminates per step. Bounds the achievable speedup
                    // independent of GPU compute contention.
                    fprintf(stderr, "s3gen: [unet-b2 host build+alloc] step %d = %.2f ms\n", step,
                            (ggml_time_us() - t_alloc0) / 1000.0);
                }
                static int b2_diag_seen = 0;
                if (!b2_diag_seen && c->verbosity >= 1) {
                    fprintf(stderr, "s3gen: [unet-b2 step 0] n_nodes=%d n_splits=%d\n", ggml_graph_n_nodes(gf_b2),
                            ggml_backend_sched_get_n_splits(c->sched));
                    b2_diag_seen = 1;
                }

                ggml_backend_tensor_set(ggml_graph_get_tensor(gf_b2, "unet_input_b2"), b2_input.data(), 0,
                                        b2_input.size() * sizeof(float));
                ggml_backend_tensor_set(ggml_graph_get_tensor(gf_b2, "time_emb"), t_sin.data(), 0,
                                        t_sin.size() * sizeof(float));
                ggml_backend_tensor_set(ggml_graph_get_tensor(gf_b2, "mask"), mask_data.data(), 0,
                                        mask_data.size() * sizeof(float));

                if (core_sched_prof::compute(c->sched, gf_b2, "chatterbox.flow") != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "s3gen: UNet1D b2 compute failed\n");
                    break;
                }
            }

            // Output: (T, 80, 2) — batch 0 = cond, batch 1 = uncond.
            ggml_tensor* out_b2 = ggml_graph_get_tensor(gf_b2, "denoiser_out_b2");
            if (step == 0 && c->verbosity >= 1) {
                fprintf(stderr, "s3gen: [b2] denoiser out ne=(%d, %d, %d)\n", (int)out_b2->ne[0], (int)out_b2->ne[1],
                        (int)out_b2->ne[2]);
            }
            const size_t nb_b2 = ggml_nbytes(out_b2);
            std::vector<float> vb2(nb_b2 / sizeof(float));
            ggml_backend_tensor_get(out_b2, vb2.data(), 0, nb_b2);

            // vb2 layout: [cond: T*80 floats | uncond: T*80 floats]
            // data[ch * T + t] for cond; data[T*80 + ch * T + t] for uncond.
            int out_T = (int)out_b2->ne[0];
            int use_T = std::min(out_T, T_mel);
            int use_C = std::min((int)out_b2->ne[1], 80);

            for (int ch = 0; ch < use_C; ch++) {
                for (int t = 0; t < use_T; t++) {
                    float vc = vb2[ch * out_T + t];
                    float vu = vb2[out_T * 80 + ch * out_T + t];
                    x[ch * T_mel + t] += dt * ((1.0f + cfg_rate) * vc - cfg_rate * vu);
                }
            }

            if (c->verbosity >= 2 || dump_stages) {
                float rms = 0.0f;
                for (float v : x)
                    rms += v * v;
                rms = std::sqrt(rms / x.size());
                fprintf(stderr, "s3gen: CFM step %d/%d (t=%.3f→%.3f) x_rms=%.4f [b2]\n", step + 1, n_steps, t_val,
                        r_val, rms);
            }
            continue;
        }

        // ── Single-pass path (meanflow or cfg=0) ─────────────────────────────
        ggml_cgraph* gf = build_graph_unet1d(c, T_mel);

        auto run_denoiser = [&](const std::vector<float>& input) -> std::vector<float> {
            ggml_backend_sched_reset(c->sched);
            s3gen_maybe_pin_graph_to_cpu(c, gf, s3gen_subgraph::unet);
            if (!ggml_backend_sched_alloc_graph(c->sched, gf)) {
                fprintf(stderr, "s3gen: failed to alloc UNet1D graph\n");
                return {};
            }
            static int unet_diag_seen = 0;
            if (!unet_diag_seen && (c->verbosity >= 2 || s3gen_env_force_cpu(s3gen_subgraph::unet))) {
                fprintf(stderr, "s3gen: [unet post-alloc] n_splits=%d (pin=%d)\n",
                        ggml_backend_sched_get_n_splits(c->sched), s3gen_env_force_cpu(s3gen_subgraph::unet) ? 1 : 0);
                unet_diag_seen = 1;
            }
            ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "unet_input"), input.data(), 0,
                                    input.size() * sizeof(float));
            ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "time_emb"), t_sin.data(), 0,
                                    t_sin.size() * sizeof(float));
            ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "mask"), mask_data.data(), 0,
                                    mask_data.size() * sizeof(float));
            if (core_sched_prof::compute(c->sched, gf, "chatterbox.flow") != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "s3gen: UNet1D compute failed\n");
                return {};
            }
            ggml_tensor* out = ggml_graph_get_tensor(gf, "denoiser_out");
            if (step == 0 && c->verbosity >= 1) {
                fprintf(stderr, "s3gen: denoiser out ne=(%d, %d)\n", (int)out->ne[0], (int)out->ne[1]);
            }
            size_t nb = ggml_nbytes(out);
            std::vector<float> v(nb / sizeof(float));
            ggml_backend_tensor_get(out, v.data(), 0, nb);
            return v;
        };

        std::vector<float> v_cond = run_denoiser(unet_input);
        if (v_cond.empty())
            break;

        std::vector<float> v_uncond;
        if (cfg_rate > 0.0f && !meanflow) {
            // Interval-CFG: recompute the uncond pass on the first + last step and
            // every K-th step; otherwise reuse the cached uncond velocity (the approximation).
            const bool recompute_unc =
                !cfg_interval_on || v_uncond_cache.empty() || (step % cfg_interval == 0) || (step == n_steps - 1);
            if (recompute_unc) {
                v_uncond = run_denoiser(std::vector<float>(T_mel * 320, 0.0f));
                if (cfg_interval_on && !v_uncond.empty())
                    v_uncond_cache = v_uncond;
            } else {
                v_uncond = v_uncond_cache; // reuse stale uncond velocity
            }
        }

        ggml_tensor* out_t = ggml_graph_get_tensor(gf, "denoiser_out");
        int out_T = (int)out_t->ne[0];
        int out_C = (out_t->ne[1] > 1) ? (int)out_t->ne[1] : 1;
        int use_T = std::min(out_T, T_mel);
        int use_C = std::min(out_C, 80);

        for (int ch = 0; ch < use_C; ch++) {
            for (int t = 0; t < use_T; t++) {
                float vc = v_cond[ch * out_T + t];
                float v;
                if (!v_uncond.empty()) {
                    float vu = v_uncond[ch * out_T + t];
                    v = (1.0f + cfg_rate) * vc - cfg_rate * vu;
                } else {
                    v = vc;
                }
                x[ch * T_mel + t] += dt * v;
            }
        }

        if (c->verbosity >= 2 || dump_stages) {
            float rms = 0.0f;
            for (float v : x)
                rms += v * v;
            rms = std::sqrt(rms / x.size());
            fprintf(stderr, "s3gen: CFM step %d/%d (t=%.3f→%.3f) x_rms=%.4f\n", step + 1, n_steps, t_val, r_val, rms);
        }
        if (dump_stages) {
            fprintf(stderr, "s3gen[dump]: cfm_step_%d (t=0,ch=0..4): ", step);
            for (int ch = 0; ch < 5; ch++)
                fprintf(stderr, "%.6f ", x[ch * T_mel + 0]);
            fprintf(stderr, "\n");
            float v_rms = 0;
            for (float v : v_cond)
                v_rms += v * v;
            v_rms = std::sqrt(v_rms / v_cond.size());
            fprintf(stderr, "s3gen[dump]: velocity_rms=%.4f\n", v_rms);
        }
    }

    return x;
}

// ── HiFTGenerator vocoder ────────────────────────────────────────
//
// HiFTNet: Neural Source Filter + iSTFTNet (https://arxiv.org/abs/2309.09493)
//
// Full architecture:
//   1. F0 predictor: 5× Conv1d(k=3,p=1) → ELU + Linear → |F0|
//   2. SineGen: F0 → harmonic source waveform
//   3. conv_pre(80→512,k=7) → 3 upsample stages (ConvTranspose1d + ResBlocks)
//   4. Source fusion at each stage (STFT of source → down-conv → add)
//   5. conv_post(64→18,k=7) → split to magnitude(9) + phase(9) → iSTFT
//
// Current implementation: F0 predictor (real weights) + simplified iSTFT.
// The full ConvTranspose1d + ResBlock + Snake chain is a follow-up.

// Run F0 predictor: mel (T, 80) → F0 (T,)
static std::vector<float> run_f0_predictor(chatterbox_s3gen_context* c,
                                           const std::vector<float>& mel, // (80, T_mel) channel-first
                                           int T_mel) {
    // F0 predictor: 5× Conv1d(80→512, k=3, p=1) + ELU, then Linear(512→1) → abs()
    // Run on CPU since it's small
    const int C = 512;
    const int K = 3;

    // Convert mel to (T, 80) row-major for Conv1d processing
    std::vector<float> x(T_mel * 80);
    for (int t = 0; t < T_mel; t++)
        for (int c2 = 0; c2 < 80; c2++)
            x[t * 80 + c2] = mel[c2 * T_mel + t];

    // 5 conv layers
    for (int layer = 0; layer < 5; layer++) {
        char wn[48], bn[48];
        std::snprintf(wn, sizeof(wn), "s3.v.f0.cn.%d.weight", layer * 2);
        std::snprintf(bn, sizeof(bn), "s3.v.f0.cn.%d.bias", layer * 2);
        ggml_tensor* wt = T(c, wn);
        ggml_tensor* bt = T(c, bn);
        if (!wt)
            continue;

        int C_in = (layer == 0) ? 80 : C;
        int C_out = C;

        // Read weights with automatic dequantization (handles F32/F16/Q8_0/Q4_K/etc)
        size_t n_elem = (size_t)K * C_in * C_out;
        std::vector<float> w_f32(n_elem);
        std::vector<float> b(C_out, 0.0f);
        {
            std::vector<char> raw(ggml_nbytes(wt));
            ggml_backend_tensor_get(wt, raw.data(), 0, raw.size());
            if (wt->type == GGML_TYPE_F32) {
                std::memcpy(w_f32.data(), raw.data(), n_elem * sizeof(float));
            } else {
                // Use ggml's built-in dequantize for any quantized type
                const auto* type_traits = ggml_get_type_traits(wt->type);
                if (type_traits && type_traits->to_float) {
                    type_traits->to_float(raw.data(), w_f32.data(), (int)n_elem);
                } else if (wt->type == GGML_TYPE_F16) {
                    const ggml_fp16_t* w16 = (const ggml_fp16_t*)raw.data();
                    for (size_t i = 0; i < n_elem; i++)
                        w_f32[i] = ggml_fp16_to_fp32(w16[i]);
                }
            }
        }
        if (bt)
            ggml_backend_tensor_get(bt, b.data(), 0, C_out * sizeof(float));

        // Conv1d(k=3,p=1) + ELU. Runtime dispatch selects AVX-512F, AVX2
        // or NEON when supported, with a scalar fallback. Each SIMD lane
        // preserves the original k -> ci accumulation order, and rows are
        // partitioned using the Chatterbox thread budget in c->n_threads.
        std::vector<float> out(T_mel * C_out, 0.0f);
        core_chatterbox_f0::Conv1dEluK3{x.data(), w_f32.data(), b.data(), out.data(), T_mel, C_in, C_out}.run(
            c->n_threads);
        x = std::move(out);
    }

    // Linear classifier: (512 → 1) + abs
    ggml_tensor* cls_w = T(c, "s3.v.f0.cls.weight");
    ggml_tensor* cls_b = T(c, "s3.v.f0.cls.bias");
    std::vector<float> f0(T_mel, 0.0f);
    if (cls_w) {
        std::vector<float> cw_f32(C);
        {
            std::vector<char> raw(ggml_nbytes(cls_w));
            ggml_backend_tensor_get(cls_w, raw.data(), 0, raw.size());
            if (cls_w->type == GGML_TYPE_F32) {
                std::memcpy(cw_f32.data(), raw.data(), C * sizeof(float));
            } else {
                const auto* type_traits = ggml_get_type_traits(cls_w->type);
                if (type_traits && type_traits->to_float) {
                    type_traits->to_float(raw.data(), cw_f32.data(), C);
                } else if (cls_w->type == GGML_TYPE_F16) {
                    const ggml_fp16_t* cw16 = (const ggml_fp16_t*)raw.data();
                    for (int i = 0; i < C; i++)
                        cw_f32[i] = ggml_fp16_to_fp32(cw16[i]);
                }
            }
        }
        float cb = 0.0f;
        if (cls_b)
            ggml_backend_tensor_get(cls_b, &cb, 0, sizeof(float));

        for (int t = 0; t < T_mel; t++) {
            float sum = cb;
            for (int i = 0; i < C; i++)
                sum += cw_f32[i] * x[t * C + i];
            f0[t] = std::abs(sum);
        }
    }

    return f0;
}

// Model-specific ResBlock logic; layout conversion + custom Conv1d execution
// live in core_hift_simdconv and are shared with CosyVoice3.
static ggml_tensor* hift_simd_to_tm(ggml_context* ctx, ggml_tensor* x) {
    return core_hift_simdconv::to_time_major(ctx, x);
}

static ggml_tensor* hift_simd_from_tm(ggml_context* ctx, ggml_tensor* x_tm) {
    return core_hift_simdconv::from_time_major(ctx, x_tm);
}

static ggml_tensor* hift_snake_tm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* alpha) {
    return alpha ? core_cpu_snake::snake_alpha(ctx, x, alpha) : x;
}

static ggml_tensor* hift_resblock_simd_tm(ggml_context* ctx, chatterbox_s3gen_context* c, ggml_tensor* x,
                                          const char* prefix, int index, const chatterbox_hift_simd_resblock& rb) {
    for (int d = 0; d < 3; ++d) {
        ggml_tensor* residual = x;
        char key[64];
        std::snprintf(key, sizeof(key), "%s.%d.a1.%d.alpha", prefix, index, d);
        x = hift_snake_tm(ctx, x, T(c, key));
        x = core_hift_simdconv::conv_tm(ctx, x, rb.c1[d], c->n_threads);
        std::snprintf(key, sizeof(key), "%s.%d.a2.%d.alpha", prefix, index, d);
        x = hift_snake_tm(ctx, x, T(c, key));
        x = core_hift_simdconv::conv_tm(ctx, x, rb.c2[d], c->n_threads);
        x = ggml_add(ctx, x, residual);
    }
    return x;
}

// HiFTGenerator vocoder: mel (80, T) → waveform via learned upsampling + iSTFT
//
// Architecture: conv_pre(80→512) → 3 upsample stages with ConvTranspose1d
// → conv_post(64→18) → split magnitude(9)/phase(9) → iSTFT(n_fft=16, hop=4)
//
// Each upsample stage: LeakyReLU → ConvTranspose1d(↑) → source_fusion → 3 ResBlocks
// Total upsample factor: 8 × 5 × 3 = 120, then iSTFT hop=4 → 480 samples/mel_frame
//
// For now: simplified path using conv_pre + conv_post + iSTFT, skipping
// the intermediate ResBlocks and source fusion. This produces usable
// (if noisy) audio because the learned conv_pre/post capture the mel→wav mapping.

// stage_dump: if non-null, map is filled with named stage outputs after graph compute.
static std::vector<float> hift_vocoder_cpu(chatterbox_s3gen_context* c,
                                           const std::vector<float>& mel, // (80, T_mel) channel-first
                                           int T_mel, const float* source_stft_cf = nullptr, int T_src_ext = 0,
                                           std::map<std::string, std::vector<float>>* stage_dump = nullptr) {
    if (c->verbosity >= 2) {
        float mel_rms = 0, mel_min = 1e30f, mel_max = -1e30f;
        for (size_t i = 0; i < mel.size(); i++) {
            mel_rms += mel[i] * mel[i];
            mel_min = std::min(mel_min, mel[i]);
            mel_max = std::max(mel_max, mel[i]);
        }
        mel_rms = std::sqrt(mel_rms / mel.size());
        fprintf(stderr, "s3gen: vocoder mel T=%d rms=%.3f min=%.3f max=%.3f\n", T_mel, mel_rms, mel_min, mel_max);
    }

    // Build and run HiFTGenerator ggml graph:
    // conv_pre(80→512,k=7) → 3× [LeakyReLU → ConvTranspose1d(↑) → skip ResBlocks]
    // → LeakyReLU → conv_post(64→18,k=7) → split mag(9)/phase(9) → iSTFT
    const int istft_nfft = 16;
    const int istft_hop = 4;

    // Build graph
    ggml_init_params ip = {c->compute_meta.size(), c->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 8192, false);

    // Input: mel (T_mel, 80) in ggml layout
    ggml_tensor* x = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, T_mel, 80);
    ggml_set_name(x, "voc_mel");
    ggml_set_input(x);

    // conv_pre: Conv1d(80→512, k=7, padding=3)
    ggml_tensor* cpre_w = T(c, "s3.v.cpre.weight");
    ggml_tensor* cpre_b = T(c, "s3.v.cpre.bias");
    if (cpre_w) {
        x = ggml_conv_1d(ctx0, cpre_w, x, 1, 3, 1);
        if (cpre_b)
            x = ggml_add(ctx0, x, ggml_reshape_2d(ctx0, cpre_b, 1, (int)cpre_b->ne[0]));
    }
    ggml_set_name(x, "voc_conv_pre");
    ggml_set_output(x);

    // Source STFT input (from SineGen → STFT): 18 channels (real + imag)
    // Total audio length = T_mel * 120 (upsample) * 4 (iSTFT hop)
    // Source operates at audio rate: T_audio = T_mel * upsample_total * istft_hop
    // STFT of source: n_frames ≈ T_audio
    // For simplicity, we compute source length from T_mel and provide it as input
    int T_audio = T_mel * 120 * 4; // total audio samples
    // Upstream torch.stft runs with center=True and pad_mode='reflect',
    // which yields floor(T_audio / hop) + 1 frames.
    int T_src = T_audio / istft_hop + 1;
    if (source_stft_cf && T_src_ext > 0)
        T_src = T_src_ext;
    ggml_tensor* s_stft = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, T_src, 18);
    ggml_set_name(s_stft, "source_stft");
    ggml_set_input(s_stft);

    // Detailed stage dumps retain the legacy layout so their byte interpretation stays stable.
    const bool use_simdconv = c->hift_simdconv_enabled && stage_dump == nullptr;

    // 3 upsample stages
    const int strides[] = {8, 5, 3};
    const int kernels[] = {16, 11, 7};
    for (int stage = 0; stage < 3; stage++) {
        // LeakyReLU(0.1)
        x = ggml_leaky_relu(ctx0, x, 0.1f, false);

        // ConvTranspose1d
        char wn[32], bn[32];
        std::snprintf(wn, sizeof(wn), "s3.v.ups.%d.weight", stage);
        std::snprintf(bn, sizeof(bn), "s3.v.ups.%d.bias", stage);
        ggml_tensor* up_w = T(c, wn);
        ggml_tensor* up_b = T(c, bn);
        if (up_w) {
            int s = strides[stage];
            int k = kernels[stage];
            int p = (k - s) / 2;
            ggml_tensor* wp = (stage < chatterbox_s3gen_context::kMaxUps) ? c->ups_w_perm[stage] : nullptr;
            if (wp) {
                x = core_convt::convt1d_decomp_tf(ctx0, x, wp, up_b, s, k, p, p);
            } else {
                int T_in = (int)x->ne[0];
                x = ggml_conv_transpose_1d(ctx0, up_w, x, s, 0, 1);
                if (p > 0) {
                    int T_want = T_in * s;
                    int C_out = (int)x->ne[1];
                    x = ggml_view_2d(ctx0, x, T_want, C_out, x->nb[1], p * x->nb[0]);
                    x = ggml_cont(ctx0, x);
                }
                if (up_b)
                    x = ggml_add(ctx0, x, ggml_reshape_2d(ctx0, up_b, 1, (int)up_b->ne[0]));
            }
        }
        // Reflection pad at last upsample stage: ReflectionPad1d((1, 0))
        // Python: if i == num_upsamples - 1: x = self.reflection_pad(x)
        if (stage == 2) {
            // Reflect-pad 1 sample on left: x[-1] is prepended
            // x has ne=(T, C). Take the second sample (index 1), prepend it.
            int C_x = (int)x->ne[1];
            // reflection pad left=1: new[0] = x[1], new[1..T] = x[0..T-1]
            ggml_tensor* pad_sample = ggml_view_2d(ctx0, x, 1, C_x, x->nb[1], 1 * x->nb[0]); // x[:,1]
            pad_sample = ggml_cont(ctx0, pad_sample);
            x = ggml_concat(ctx0, pad_sample, x, 0); // prepend → (T+1, C)
        }
        {
            char uname[32];
            std::snprintf(uname, sizeof(uname), "voc_ups_%d", stage);
            ggml_set_name(x, uname);
            ggml_set_output(x);
        }

        // Source fusion: source_downs[i](s_stft) → source_resblocks[i] → add
        char sd_wn[32], sd_bn[32];
        std::snprintf(sd_wn, sizeof(sd_wn), "s3.v.sd.%d.weight", stage);
        std::snprintf(sd_bn, sizeof(sd_bn), "s3.v.sd.%d.bias", stage);
        ggml_tensor* sd_w = T(c, sd_wn);
        ggml_tensor* sd_b = T(c, sd_bn);
        if (sd_w && s_stft) {
            const int sd_strides[] = {15, 3, 1};
            const int sd_pads[] = {7, 1, 0};
            ggml_tensor* si = ggml_conv_1d(ctx0, sd_w, s_stft, sd_strides[stage], sd_pads[stage], 1);
            if (sd_b)
                si = ggml_add(ctx0, si, ggml_reshape_2d(ctx0, sd_b, 1, (int)sd_b->ne[0]));
            const int srb_kernels[] = {7, 7, 11};
            const int srb_dilations[][3] = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
            if (use_simdconv) {
                ggml_tensor* si_tm = hift_simd_to_tm(ctx0, si);
                si_tm = hift_resblock_simd_tm(ctx0, c, si_tm, "s3.v.srb", stage, c->hift_source_simd[stage]);
                si = hift_simd_from_tm(ctx0, si_tm);
            } else {
                ggml_tensor* srb_in = si;
                for (int d = 0; d < 3; d++) {
                    char key2[48];
                    int dil = srb_dilations[stage][d];
                    int k2 = srb_kernels[stage];
                    int pad2 = (k2 * dil - dil) / 2;
                    std::snprintf(key2, sizeof(key2), "s3.v.srb.%d.a1.%d.alpha", stage, d);
                    ggml_tensor* sa1 = T(c, key2);
                    if (sa1) {
                        ggml_tensor* a = ggml_reshape_2d(ctx0, sa1, 1, (int)sa1->ne[0]);
                        ggml_tensor* ax = ggml_mul(ctx0, si, a);
                        ggml_tensor* s_ax = ggml_sin(ctx0, ax);
                        // Snake: x + sin^2(α x) / (α + ε). Python applies ε = 1e-9 inside the
                        // divisor (chatterbox/models/s3gen/transformer/activation.py:71,82) to
                        // tame the trained-α-near-zero case; we must match it bit-for-bit, since
                        // small post-training α values at specific channels otherwise blow up
                        // the source-resblock branch and contaminate the late upsample stages.
                        ggml_tensor* a_safe = ggml_scale_bias(ctx0, a, 1.0f, 1e-9f);
                        si = ggml_add(ctx0, si, ggml_div(ctx0, ggml_mul(ctx0, s_ax, s_ax), a_safe));
                    }
                    std::snprintf(key2, sizeof(key2), "s3.v.srb.%d.c1.%d.weight", stage, d);
                    ggml_tensor* sc1w = T(c, key2);
                    std::snprintf(key2, sizeof(key2), "s3.v.srb.%d.c1.%d.bias", stage, d);
                    ggml_tensor* sc1b = T(c, key2);
                    if (sc1w) {
                        si = ggml_conv_1d(ctx0, sc1w, si, 1, pad2, dil);
                        if (sc1b)
                            si = ggml_add(ctx0, si, ggml_reshape_2d(ctx0, sc1b, 1, (int)sc1b->ne[0]));
                    }
                    std::snprintf(key2, sizeof(key2), "s3.v.srb.%d.a2.%d.alpha", stage, d);
                    ggml_tensor* sa2 = T(c, key2);
                    if (sa2) {
                        ggml_tensor* a2 = ggml_reshape_2d(ctx0, sa2, 1, (int)sa2->ne[0]);
                        ggml_tensor* ax2 = ggml_mul(ctx0, si, a2);
                        ggml_tensor* s_ax2 = ggml_sin(ctx0, ax2);
                        ggml_tensor* a2_safe = ggml_scale_bias(ctx0, a2, 1.0f, 1e-9f);
                        si = ggml_add(ctx0, si, ggml_div(ctx0, ggml_mul(ctx0, s_ax2, s_ax2), a2_safe));
                    }
                    std::snprintf(key2, sizeof(key2), "s3.v.srb.%d.c2.%d.weight", stage, d);
                    ggml_tensor* sc2w = T(c, key2);
                    std::snprintf(key2, sizeof(key2), "s3.v.srb.%d.c2.%d.bias", stage, d);
                    ggml_tensor* sc2b = T(c, key2);
                    if (sc2w) {
                        int p2 = (k2 - 1) / 2;
                        si = ggml_conv_1d(ctx0, sc2w, si, 1, p2, 1);
                        if (sc2b)
                            si = ggml_add(ctx0, si, ggml_reshape_2d(ctx0, sc2b, 1, (int)sc2b->ne[0]));
                    }
                    si = ggml_add(ctx0, si, srb_in);
                    srb_in = si;
                }
            }
            int T_x = (int)x->ne[0];
            int T_si = (int)si->ne[0];
            int T_min = std::min(T_x, T_si);
            if (T_si > T_min) {
                si = ggml_view_2d(ctx0, si, T_min, (int)si->ne[1], si->nb[1], 0);
                si = ggml_cont(ctx0, si);
            }
            if (T_x > T_min) {
                x = ggml_view_2d(ctx0, x, T_min, (int)x->ne[1], x->nb[1], 0);
                x = ggml_cont(ctx0, x);
            }
            // Expose final source-fusion result and post-fusion resblock input so
            // the diff harness can localise drift between source_downs + source_resblocks
            // and the main resblock chain. Cheap to dump (single ggml_set_output per
            // upsample stage) and the only reliable way to catch source_stft layout
            // bugs of the kind fixed in 73ef0d10.
            if (stage_dump) {
                char sname[32];
                std::snprintf(sname, sizeof(sname), "voc_si_%d", stage);
                ggml_set_name(si, sname);
                ggml_set_output(si);
            }
            x = ggml_add(ctx0, x, si);
            if (stage_dump) {
                char rname[32];
                std::snprintf(rname, sizeof(rname), "voc_rb_input_%d", stage);
                ggml_set_name(x, rname);
                ggml_set_output(x);
            }
        }

        // ResBlocks: 3 per stage, each run INDEPENDENTLY on the same input,
        // then outputs averaged: x = (rb0(x) + rb1(x) + rb2(x)) / 3
        const int rb_kernels[] = {3, 7, 11};
        const int rb_dilations[][3] = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
        if (use_simdconv) {
            ggml_tensor* rb_input_tm = hift_simd_to_tm(ctx0, x);
            ggml_tensor* rb_sum_tm = nullptr;
            for (int rb = 0; rb < 3; ++rb) {
                const int rb_idx = stage * 3 + rb;
                ggml_tensor* r =
                    hift_resblock_simd_tm(ctx0, c, rb_input_tm, "s3.v.rb", rb_idx, c->hift_main_simd[rb_idx]);
                rb_sum_tm = rb_sum_tm ? ggml_add(ctx0, rb_sum_tm, r) : r;
            }
            x = hift_simd_from_tm(ctx0, ggml_scale(ctx0, rb_sum_tm, 1.0f / 3.0f));
        } else {
            ggml_tensor* rb_sum = nullptr;
            ggml_tensor* rb_input = x; // save input for each independent ResBlock
            for (int rb = 0; rb < 3; rb++) {
                x = rb_input; // reset to same input for each ResBlock
                int rb_idx = stage * 3 + rb;
                // ResBlock: for each of 3 dilated passes: snake1 → conv1(dilated) → snake2 → conv2 → residual
                ggml_tensor* rb_residual = x;
                for (int d = 0; d < 3; d++) {
                    char key[48];
                    int dil = rb_dilations[rb][d];
                    int k = rb_kernels[rb];
                    int pad = (k * dil - dil) / 2; // get_padding(k, dil)

                    // Snake activation 1: x + (1/alpha) * sin²(alpha * x)
                    std::snprintf(key, sizeof(key), "s3.v.rb.%d.a1.%d.alpha", rb_idx, d);
                    ggml_tensor* alpha1 = T(c, key);
                    if (alpha1) {
                        ggml_tensor* a = ggml_reshape_2d(ctx0, alpha1, 1, (int)alpha1->ne[0]);
                        ggml_tensor* ax = ggml_mul(ctx0, x, a);
                        ggml_tensor* sin_ax = ggml_sin(ctx0, ax);
                        ggml_tensor* sin2 = ggml_mul(ctx0, sin_ax, sin_ax);
                        // ε = 1e-9 to match Python's Snake.no_div_by_zero
                        // (s3gen/transformer/activation.py:71). Same fix as in source-resblock above.
                        ggml_tensor* a_safe = ggml_scale_bias(ctx0, a, 1.0f, 1e-9f);
                        ggml_tensor* sin2_over_a = ggml_div(ctx0, sin2, a_safe);
                        x = ggml_add(ctx0, x, sin2_over_a);
                    }
                    // Debug markers for sub-operations within snake1
                    if (stage_dump && stage == 0 && rb == 0) {
                        char dname[48];
                        std::snprintf(dname, sizeof(dname), "voc_rb0k0_snake1_d%d", d);
                        ggml_set_name(x, dname);
                        ggml_set_output(x);
                        if (d == 0) {
                            // Also dump the alpha*x and sin²/alpha intermediates
                            if (alpha1) {
                                ggml_tensor* a = ggml_reshape_2d(ctx0, alpha1, 1, (int)alpha1->ne[0]);
                                ggml_set_name(a, "dbg_alpha_reshaped");
                                ggml_set_output(a);
                            }
                        }
                    }

                    // Conv1d with dilation
                    std::snprintf(key, sizeof(key), "s3.v.rb.%d.c1.%d.weight", rb_idx, d);
                    ggml_tensor* c1w = T(c, key);
                    std::snprintf(key, sizeof(key), "s3.v.rb.%d.c1.%d.bias", rb_idx, d);
                    ggml_tensor* c1b = T(c, key);
                    if (c1w) {
                        x = ggml_conv_1d(ctx0, c1w, x, 1, pad, dil);
                        if (c1b)
                            x = ggml_add(ctx0, x, ggml_reshape_2d(ctx0, c1b, 1, (int)c1b->ne[0]));
                    }
                    if (stage_dump && stage == 0 && rb == 0) {
                        char dname[48];
                        std::snprintf(dname, sizeof(dname), "voc_rb0k0_conv1_d%d", d);
                        ggml_set_name(x, dname);
                        ggml_set_output(x);
                    }

                    // Snake activation 2
                    std::snprintf(key, sizeof(key), "s3.v.rb.%d.a2.%d.alpha", rb_idx, d);
                    ggml_tensor* alpha2 = T(c, key);
                    if (alpha2) {
                        ggml_tensor* a2 = ggml_reshape_2d(ctx0, alpha2, 1, (int)alpha2->ne[0]);
                        ggml_tensor* ax2 = ggml_mul(ctx0, x, a2);
                        ggml_tensor* sin_ax2 = ggml_sin(ctx0, ax2);
                        ggml_tensor* sin2_2 = ggml_mul(ctx0, sin_ax2, sin_ax2);
                        ggml_tensor* a2_safe = ggml_scale_bias(ctx0, a2, 1.0f, 1e-9f);
                        ggml_tensor* sin2_over_a2 = ggml_div(ctx0, sin2_2, a2_safe);
                        x = ggml_add(ctx0, x, sin2_over_a2);
                    }
                    if (stage_dump && stage == 0 && rb == 0) {
                        char dname[48];
                        std::snprintf(dname, sizeof(dname), "voc_rb0k0_snake2_d%d", d);
                        ggml_set_name(x, dname);
                        ggml_set_output(x);
                    }

                    // Conv2 (dilation=1)
                    std::snprintf(key, sizeof(key), "s3.v.rb.%d.c2.%d.weight", rb_idx, d);
                    ggml_tensor* c2w = T(c, key);
                    std::snprintf(key, sizeof(key), "s3.v.rb.%d.c2.%d.bias", rb_idx, d);
                    ggml_tensor* c2b = T(c, key);
                    if (c2w) {
                        int pad2 = (k - 1) / 2; // dilation=1, symmetric padding
                        x = ggml_conv_1d(ctx0, c2w, x, 1, pad2, 1);
                        if (c2b)
                            x = ggml_add(ctx0, x, ggml_reshape_2d(ctx0, c2b, 1, (int)c2b->ne[0]));
                    }
                    if (stage_dump && stage == 0 && rb == 0) {
                        char dname[48];
                        std::snprintf(dname, sizeof(dname), "voc_rb0k0_conv2_d%d", d);
                        ggml_set_name(x, dname);
                        ggml_set_output(x);
                    }

                    // Residual
                    x = ggml_add(ctx0, x, rb_residual);
                    rb_residual = x;
                    if (stage_dump && stage == 0 && rb == 0) {
                        char dname[48];
                        std::snprintf(dname, sizeof(dname), "voc_rb0k0_res_d%d", d);
                        ggml_set_name(x, dname);
                        ggml_set_output(x);
                    }
                }
                // Accumulate for averaging
                if (!rb_sum)
                    rb_sum = x;
                else
                    rb_sum = ggml_add(ctx0, rb_sum, x);
            }
            // Average the 3 ResBlock outputs
            x = ggml_scale(ctx0, rb_sum, 1.0f / 3.0f);
        }
        {
            char rname[32];
            std::snprintf(rname, sizeof(rname), "voc_rb_%d", stage);
            ggml_set_name(x, rname);
            ggml_set_output(x);
        }
    }

    // LeakyReLU before conv_post: Python's hifigan.py:437 calls
    // F.leaky_relu(x) with NO slope argument, so it uses PyTorch's default
    // negative_slope=0.01 (NOT the lrelu_slope=0.1 used at lines 418 / 422
    // inside the upsample loop). Using 0.1 here lets ~10× more negative-side
    // signal through into conv_post, which compounds with the resblock-Snake
    // amplification at small-α channels into the cumulative
    // hift_pcm(ref_mel) cos drift to ~0.89.
    x = ggml_leaky_relu(ctx0, x, 0.01f, false);

    // conv_post: Conv1d(64→18, k=7, padding=3)
    ggml_tensor* cpost_w = T(c, "s3.v.cpost.weight");
    ggml_tensor* cpost_b = T(c, "s3.v.cpost.bias");
    if (cpost_w) {
        x = ggml_conv_1d(ctx0, cpost_w, x, 1, 3, 1);
        if (cpost_b)
            x = ggml_add(ctx0, x, ggml_reshape_2d(ctx0, cpost_b, 1, (int)cpost_b->ne[0]));
    }

    ggml_set_name(x, "voc_conv_post");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    ggml_free(ctx0);

    // Execute graph
    ggml_backend_sched_reset(c->sched);
    s3gen_maybe_pin_graph_to_cpu(c, gf, s3gen_subgraph::vocoder);
    if (!ggml_backend_sched_alloc_graph(c->sched, gf)) {
        fprintf(stderr, "s3gen: failed to alloc vocoder graph\n");
        // Fallback to noise
        return std::vector<float>(T_mel * 480, 0.0f);
    }
    if (c->verbosity >= 2 || s3gen_env_force_cpu(s3gen_subgraph::vocoder)) {
        fprintf(stderr, "s3gen: [vocoder post-alloc] n_splits=%d (pin=%d)\n", ggml_backend_sched_get_n_splits(c->sched),
                s3gen_env_force_cpu(s3gen_subgraph::vocoder) ? 1 : 0);
    }

    // Set mel input: ggml tensor ne[0]=T, ne[1]=80 → data stored as
    // data[c * T + t] (channel-first, T is the fast axis).
    // Our mel is already channel-first (80, T) → no conversion needed!
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "voc_mel"), mel.data(), 0, mel.size() * sizeof(float));

    // Generate source STFT: F0 prediction → SineGen(9 harmonics) → Linear+tanh → STFT
    // Python: f0 = f0_predictor(mel) → upsample(120x) → SineGen → SourceModuleHnNSF → STFT
    {
        ggml_tensor* src_t = ggml_graph_get_tensor(gf, "source_stft");
        if (src_t) {
            std::vector<float> src_stft((size_t)T_src * 18, 0.0f);
            if (source_stft_cf && T_src_ext > 0) {
                std::memcpy(src_stft.data(), source_stft_cf, src_stft.size() * sizeof(float));
            } else {
                const float sine_amp = 0.1f;
                const float noise_std = 0.003f;
                const int n_harm_plus1 = 9; // fundamental + 8 overtones
                const float sr = 24000.0f;
                const int stft_nfft = istft_nfft;     // 16
                const int stft_hop = istft_hop;       // 4
                const int n_freq = stft_nfft / 2 + 1; // 9
                const int upsample_factor = 120;      // 8*5*3

                // 1. Predict F0 from mel
                std::vector<float> f0 = run_f0_predictor(c, mel, T_mel);
                if (c->verbosity >= 2) {
                    float f0_mean = 0, f0_max = 0;
                    int f0_voiced = 0;
                    for (int t = 0; t < T_mel; t++) {
                        f0_mean += f0[t];
                        if (f0[t] > f0_max)
                            f0_max = f0[t];
                        if (f0[t] > 0)
                            f0_voiced++;
                    }
                    f0_mean /= T_mel;
                    fprintf(stderr, "s3gen: F0 mean=%.1f max=%.1f voiced=%d/%d\n", f0_mean, f0_max, f0_voiced, T_mel);
                }

                // 2. Upsample F0 to audio rate (nearest-neighbor)
                // Python: f0_upsamp = Upsample(scale_factor=prod(upsample_rates)*hop_len)
                //         = Upsample(120 * 4 = 480). Divisor must be 480, not 120.
                const int total_upsample = upsample_factor * stft_hop; // 480
                int T_audio = T_mel * total_upsample;
                std::vector<float> f0_up(T_audio);
                for (int t = 0; t < T_audio; t++)
                    f0_up[t] = f0[t / total_upsample];

                // 3. SineGen: 9 harmonics with phase accumulation
                uint64_t rng = 54321;
                auto next_u = [&]() -> float {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    return ((float)(rng >> 33) + 0.5f) / (float)(1ULL << 31);
                };
                auto next_gauss = [&]() -> float {
                    float u1 = next_u(), u2 = next_u();
                    if (u1 < 1e-7f)
                        u1 = 1e-7f;
                    return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * (float)M_PI * u2);
                };

                // Random initial phase per harmonic (fundamental=0)
                std::vector<float> phase_offset(n_harm_plus1, 0.0f);
                for (int h = 1; h < n_harm_plus1; h++)
                    phase_offset[h] = (next_u() * 2.0f - 1.0f) * (float)M_PI;

                // Generate sine waves: (T_audio, 9) → voiced: sine+noise, unvoiced: noise.
                // Issue #94 follow-up: voiced/unvoiced classification uses
                // f0 > voiced_threshold where Python's HiFTGenerator passes
                // nsf_voiced_threshold=10.0f down to SineGen.voiced_threshold
                // (hifigan.py:299, 328 → SineGen.__init__:193, 197). Using
                // 0.0f here misclassified every frame with 0 < F0 ≤ 10 Hz as
                // voiced and synthesised sine harmonics there, while Python
                // emitted broadband noise — flipping the spectral character
                // of the prefix where F0 ramps up. The flipped frames pile
                // up at utterance start, which is why "Hello chatterbox
                // turbo" came out as "IN-N-Hello chatterbox turbo" /
                // "HIgh-low-world" — the leading frames got an unwanted
                // tonal precursor.
                const float voiced_threshold = 10.0f;
                std::vector<float> sine_waves((size_t)T_audio * n_harm_plus1, 0.0f);
                std::vector<float> cumphase(n_harm_plus1, 0.0f);
                for (int t = 0; t < T_audio; t++) {
                    float f0_val = f0_up[t];
                    bool voiced = (f0_val > voiced_threshold);
                    float noise_amp = voiced ? noise_std : (sine_amp / 3.0f);
                    for (int h = 0; h < n_harm_plus1; h++) {
                        float freq_norm = f0_val * (float)(h + 1) / sr;
                        cumphase[h] += freq_norm;
                        cumphase[h] -= std::floor(cumphase[h]);
                        float theta = 2.0f * (float)M_PI * cumphase[h] + phase_offset[h];
                        float sine_val = sine_amp * std::sin(theta);
                        float noise_val = noise_amp * next_gauss();
                        sine_waves[(size_t)t * n_harm_plus1 + h] = voiced ? (sine_val + noise_val) : noise_val;
                    }
                }

                // 4. SourceModuleHnNSF: Linear(9→1) + tanh
                ggml_tensor* ms_w = T(c, "s3.v.ms.ll.weight");
                ggml_tensor* ms_b = T(c, "s3.v.ms.ll.bias");
                std::vector<float> ll_w(n_harm_plus1, 0.0f);
                float ll_b = 0.0f;
                if (ms_w)
                    tensor_get_f32(ms_w, ll_w.data(), 0, n_harm_plus1);
                if (ms_b)
                    tensor_get_f32(ms_b, &ll_b, 0, 1);

                std::vector<float> source(T_audio, 0.0f);
                for (int t = 0; t < T_audio; t++) {
                    float val = ll_b;
                    for (int h = 0; h < n_harm_plus1; h++)
                        val += ll_w[h] * sine_waves[(size_t)t * n_harm_plus1 + h];
                    source[t] = std::tanh(val);
                }

                if (c->verbosity >= 1) {
                    float src_rms = 0, src_min = 1e30f, src_max = -1e30f;
                    for (auto v : source) {
                        src_rms += v * v;
                        src_min = std::min(src_min, v);
                        src_max = std::max(src_max, v);
                    }
                    src_rms = std::sqrt(src_rms / source.size());
                    fprintf(stderr,
                            "s3gen: source  rms=%.4f min=%.4f max=%.4f  ll_b=%.4f ll_w[0..2]={%.4f,%.4f,%.4f}\n",
                            src_rms, src_min, src_max, ll_b, ll_w[0], ll_w[1], ll_w[2]);
                }

                // 5. STFT of source signal (center=True, pad_mode='reflect', Hann window)
                std::vector<float> stft_win(stft_nfft);
                for (int i = 0; i < stft_nfft; i++)
                    stft_win[i] = 0.5f * (1.0f - std::cos(2.0f * (float)M_PI * i / stft_nfft));

                std::vector<float> dft_cos((size_t)n_freq * stft_nfft), dft_sin(dft_cos.size());
                for (int f = 0; f < n_freq; f++) {
                    for (int n = 0; n < stft_nfft; n++) {
                        float angle = -2.0f * (float)M_PI * f * n / stft_nfft;
                        dft_cos[f * stft_nfft + n] = std::cos(angle);
                        dft_sin[f * stft_nfft + n] = std::sin(angle);
                    }
                }

                int pad = stft_nfft / 2;
                for (int frame = 0; frame < T_src; frame++) {
                    int center = frame * stft_hop;
                    for (int f = 0; f < n_freq; f++) {
                        float re = 0.0f, im = 0.0f;
                        for (int n = 0; n < stft_nfft; n++) {
                            int src_idx = center - pad + n;
                            if (src_idx < 0)
                                src_idx = -src_idx;
                            else if (src_idx >= T_audio)
                                src_idx = 2 * T_audio - src_idx - 2;
                            src_idx = std::max(0, std::min(src_idx, T_audio - 1));
                            float s = source[src_idx];
                            float w = stft_win[n] * s;
                            re += w * dft_cos[f * stft_nfft + n];
                            im += w * dft_sin[f * stft_nfft + n];
                        }
                        src_stft[f * T_src + frame] = re;
                        src_stft[(n_freq + f) * T_src + frame] = im;
                    }
                }
            }
            if (c->verbosity >= 2) {
                float ss_rms = 0, ss_min = 1e30f, ss_max = -1e30f;
                for (auto v : src_stft) {
                    ss_rms += v * v;
                    ss_min = std::min(ss_min, v);
                    ss_max = std::max(ss_max, v);
                }
                ss_rms = std::sqrt(ss_rms / src_stft.size());
                fprintf(stderr, "s3gen: src_stft rms=%.4f min=%.4f max=%.4f  T_src=%d\n", ss_rms, ss_min, ss_max,
                        T_src);
            }
            ggml_backend_tensor_set(src_t, src_stft.data(), 0, src_stft.size() * sizeof(float));
        }
    }

    if (core_sched_prof::compute(c->sched, gf, "chatterbox.vocoder") != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "s3gen: vocoder compute failed\n");
        return std::vector<float>(T_mel * 480, 0.0f);
    }

    // Dump stage outputs if requested
    if (stage_dump) {
        const char* dump_names[] = {
            "voc_conv_pre",
            "voc_ups_0",
            "voc_si_0",
            "voc_rb_input_0",
            "voc_rb_0",
            "voc_ups_1",
            "voc_si_1",
            "voc_rb_input_1",
            "voc_rb_1",
            "voc_ups_2",
            "voc_si_2",
            "voc_rb_input_2",
            "voc_rb_2",
            "voc_conv_post",
            "voc_rb0k0_snake1_d0",
            "voc_rb0k0_conv1_d0",
            "voc_rb0k0_snake2_d0",
            "voc_rb0k0_conv2_d0",
            "voc_rb0k0_res_d0",
            "voc_rb0k0_snake1_d1",
            "voc_rb0k0_conv1_d1",
            "voc_rb0k0_snake2_d1",
            "voc_rb0k0_conv2_d1",
            "voc_rb0k0_res_d1",
            "voc_rb0k0_snake1_d2",
            "voc_rb0k0_conv1_d2",
            "voc_rb0k0_snake2_d2",
            "voc_rb0k0_conv2_d2",
            "voc_rb0k0_res_d2",
        };
        for (auto& dn : dump_names) {
            ggml_tensor* t = ggml_graph_get_tensor(gf, dn);
            if (t) {
                size_t n = ggml_nelements(t);
                auto& v = (*stage_dump)[dn];
                v.resize(n);
                ggml_backend_tensor_get(t, v.data(), 0, n * sizeof(float));
            }
        }
    }

    // Detailed sub-stage diagnostics for vocoder debugging
    if (stage_dump) {
        auto dump_tensor = [&](const char* name) {
            ggml_tensor* t = ggml_graph_get_tensor(gf, name);
            if (!t)
                return;
            int Td = (int)t->ne[0], Cd = (int)t->ne[1];
            std::vector<float> d(Td * Cd);
            ggml_backend_tensor_get(t, d.data(), 0, ggml_nbytes(t));
            float rms_v = 0;
            for (auto v : d)
                rms_v += v * v;
            rms_v = std::sqrt(rms_v / d.size());
            // ne[0]=T, ne[1]=C → data[c*T+t]
            fprintf(stderr, "  %-24s ne=(%d,%d) rms=%.6f (t=0,c=0..4)=[%.4f %.4f %.4f %.4f %.4f]\n", name, Td, Cd,
                    rms_v, d[0 * Td + 0], d[1 * Td + 0], d[2 * Td + 0], d[3 * Td + 0], d[4 * Td + 0]);
        };
        fprintf(stderr, "\n=== Vocoder sub-stage diagnostics ===\n");
        dump_tensor("voc_conv_pre");
        dump_tensor("voc_ups_0");
        for (int d = 0; d < 3; d++) {
            char n[48];
            std::snprintf(n, sizeof(n), "voc_rb0k0_snake1_d%d", d);
            dump_tensor(n);
            std::snprintf(n, sizeof(n), "voc_rb0k0_conv1_d%d", d);
            dump_tensor(n);
            std::snprintf(n, sizeof(n), "voc_rb0k0_snake2_d%d", d);
            dump_tensor(n);
            std::snprintf(n, sizeof(n), "voc_rb0k0_conv2_d%d", d);
            dump_tensor(n);
            std::snprintf(n, sizeof(n), "voc_rb0k0_res_d%d", d);
            dump_tensor(n);
        }
        dump_tensor("voc_rb_0");
        fprintf(stderr, "=== End sub-stage diagnostics ===\n\n");
    }

    // Read conv_pre diagnostic
    ggml_tensor* cpre_out = ggml_graph_get_tensor(gf, "voc_conv_pre");
    if (cpre_out && c->verbosity >= 2) {
        size_t nb = ggml_nbytes(cpre_out);
        std::vector<float> cpre_data(nb / sizeof(float));
        ggml_backend_tensor_get(cpre_out, cpre_data.data(), 0, nb);
        float rms = 0;
        for (auto v : cpre_data)
            rms += v * v;
        rms = std::sqrt(rms / cpre_data.size());
        int T_cpre = (int)cpre_out->ne[0];
        // Read (t=0, c=0..4): ggml stores as ne[0]=T, ne[1]=C → data[c * T + t]
        fprintf(stderr, "s3gen: conv_pre ne=(%d,%d) rms=%.3f (t=0,c=0..4)=[%.3f %.3f %.3f %.3f %.3f]\n", T_cpre,
                (int)cpre_out->ne[1], rms, cpre_data[0 * T_cpre + 0], cpre_data[1 * T_cpre + 0],
                cpre_data[2 * T_cpre + 0], cpre_data[3 * T_cpre + 0], cpre_data[4 * T_cpre + 0]);
    }

    // Read STFT output
    ggml_tensor* stft_out = ggml_graph_get_tensor(gf, "voc_conv_post");
    int T_stft = (int)stft_out->ne[0];
    int C_stft = (int)stft_out->ne[1]; // should be 18
    if (c->verbosity >= 1) {
        fprintf(stderr, "s3gen: vocoder STFT output (%d, %d)\n", T_stft, C_stft);
    }

    std::vector<float> stft_data(T_stft * C_stft);
    ggml_backend_tensor_get(stft_out, stft_data.data(), 0, ggml_nbytes(stft_out));

    // Diagnostic: check STFT output statistics
    if (c->verbosity >= 2) {
        float stft_rms = 0, stft_max = 0, stft_min = 1e30f;
        for (size_t i = 0; i < stft_data.size(); i++) {
            stft_rms += stft_data[i] * stft_data[i];
            if (stft_data[i] > stft_max)
                stft_max = stft_data[i];
            if (stft_data[i] < stft_min)
                stft_min = stft_data[i];
        }
        stft_rms = std::sqrt(stft_rms / stft_data.size());
        fprintf(stderr, "s3gen: STFT values range=[%.3f, %.3f] rms=%.4f\n", stft_min, stft_max, stft_rms);
        // Show first frame's 18 channels: data[ch * T_stft + 0]
        fprintf(stderr, "s3gen: STFT frame[0]: ");
        for (int ch = 0; ch < C_stft && ch < 18; ch++)
            fprintf(stderr, "%.3f ", stft_data[ch * T_stft + 0]);
        fprintf(stderr, "\n");
    }

    // iSTFT: split into magnitude (first 9 channels) and phase (last 9 channels),
    // then mirror torch.istft(center=True) on the final conv_post tensor.
    return hift_pcm_from_conv_post_impl(stft_data.data(), T_stft, T_mel, c->istft_full_idft);
}

// ── Full pipeline ───────────────────────────────────────────────

static bool chatterbox_s3gen_compute_gen_mel(struct chatterbox_s3gen_context* ctx, const int32_t* speech_tokens,
                                             int n_speech_tokens, const int32_t* prompt_tokens, int n_prompt_tokens,
                                             const float* prompt_feat, int prompt_feat_len, const float* spk_embedding,
                                             int n_cfm_steps, const float* init_noise_cf, int init_noise_T_total,
                                             std::vector<float>& gen_mel_out, int* out_T_mel) {
    if (!ctx || !speech_tokens || n_speech_tokens <= 0)
        return false;
    if (out_T_mel)
        *out_T_mel = 0;
    // Resolve the CFM step count. 0 = auto (the default since the cfm_steps
    // sentinel): meanflow/turbo distilled models use 2 steps, standard models
    // use 6 (§207). An explicit positive count (--tts-steps /
    // chatterbox_set_cfm_steps) is honoured as-is. A literal 10 with a meanflow
    // model is also treated as the legacy auto-default and mapped to 2
    // (back-compat with pre-§207 callers that passed the old default of 10).
    // NOTE: §207 changed the standard default 10→6, which silently broke the
    // old `== 10` meanflow downgrade — turbo then ran 6 meanflow steps instead
    // of 2. This resolves it at a single choke point regardless of the default.
    const bool is_meanflow = (T(ctx, "s3.fd.tmx.weight") != nullptr);
    if (n_cfm_steps <= 0 || (is_meanflow && n_cfm_steps == 10))
        n_cfm_steps = is_meanflow ? 2 : 6;

    if (ctx->verbosity >= 1) {
        fprintf(stderr, "s3gen: %d speech tokens + %d prompt tokens, %d CFM steps\n", n_speech_tokens, n_prompt_tokens,
                n_cfm_steps);
    }

    // Check for stage dump mode (per-stage intermediate comparison)
    const char* dump_env = std::getenv("CRISPASR_S3GEN_DUMP");
    bool dump_stages = dump_env && dump_env[0] == '1';

    // 1. Conformer encoder: tokens → (80, T_mel)
    int64_t t_enc0 = ggml_time_us();
    std::vector<float> h = run_conformer_encoder(ctx, speech_tokens, n_speech_tokens, prompt_tokens, n_prompt_tokens);
    ctx->last_perf.t_encoder_us = ggml_time_us() - t_enc0;

    int T_mel_total = (n_prompt_tokens + n_speech_tokens) * 2; // 2x upsample
    int T_mel_prompt = n_prompt_tokens * 2;
    int T_mel_gen = n_speech_tokens * 2;
    if (init_noise_cf && init_noise_T_total != T_mel_total) {
        fprintf(stderr, "s3gen: init noise T mismatch (%d != %d)\n", init_noise_T_total, T_mel_total);
        return false;
    }

    if (ctx->verbosity >= 1) {
        fprintf(stderr, "s3gen: encoder output T_mel=%d (prompt=%d, gen=%d)\n", T_mel_total, T_mel_prompt, T_mel_gen);
    }

    if (dump_stages) {
        // Dump encoder output for diff comparison
        // h is (80, T_mel_total) channel-first: data[ch * T + t]
        float enc_rms = 0;
        for (auto v : h)
            enc_rms += v * v;
        enc_rms = std::sqrt(enc_rms / h.size());
        fprintf(stderr, "s3gen[dump]: encoder_out (%d, %d) rms=%.4f\n", 80, T_mel_total, enc_rms);
        // Print first few values: (t=0, ch=0..4)
        fprintf(stderr, "s3gen[dump]: encoder_out (t=0,ch=0..4): ");
        for (int ch = 0; ch < 5; ch++)
            fprintf(stderr, "%.4f ", h[ch * T_mel_total + 0]);
        fprintf(stderr, "\n");
    }

    // 2. Build conditioning: prompt mel + zeros for generation region
    std::vector<float> cond(80 * T_mel_total, 0.0f);
    if (prompt_feat && prompt_feat_len > 0) {
        int copy_len = std::min(prompt_feat_len, T_mel_prompt);
        // prompt_feat is (T, 80) row-major, convert to (80, T) channel-first
        for (int t = 0; t < copy_len; t++) {
            for (int b = 0; b < 80; b++) {
                cond[b * T_mel_total + t] = prompt_feat[t * 80 + b];
            }
        }
    }

    // 3. Project speaker embedding: spk_embed_affine_layer (80, 192)
    std::vector<float> spk_proj(80, 0.0f);
    if (spk_embedding) {
        ggml_tensor* spk_w = TR(ctx, "s3.flow.spk_embed_affine_layer.weight");
        ggml_tensor* spk_b = T(ctx, "s3.flow.spk_embed_affine_layer.bias");
        std::vector<float> sw(80 * 192);
        std::vector<float> sb(80, 0.0f);
        tensor_get_f32(spk_w, sw.data(), 0, sw.size());
        if (spk_b)
            tensor_get_f32(spk_b, sb.data(), 0, sb.size());

        // Normalize embedding (L2 norm)
        float norm = 0.0f;
        for (int i = 0; i < 192; i++)
            norm += spk_embedding[i] * spk_embedding[i];
        norm = std::sqrt(norm + 1e-12f);

        for (int i = 0; i < 80; i++) {
            float sum = sb[i];
            for (int j = 0; j < 192; j++) {
                sum += sw[i * 192 + j] * (spk_embedding[j] / norm);
            }
            spk_proj[i] = sum;
        }
    }

    if (dump_stages) {
        fprintf(stderr, "s3gen[dump]: spk_proj first 5: [%.6f %.6f %.6f %.6f %.6f]\n", spk_proj[0], spk_proj[1],
                spk_proj[2], spk_proj[3], spk_proj[4]);
        // Dump conditioning mel rms
        float cond_rms = 0;
        for (auto v : cond)
            cond_rms += v * v;
        cond_rms = std::sqrt(cond_rms / cond.size());
        fprintf(stderr, "s3gen[dump]: cond rms=%.4f\n", cond_rms);
    }

    // Diagnostic: compare encoder and spk_proj with Python reference
    if (ctx->verbosity >= 2) {
        float enc_rms = 0;
        for (auto v : h)
            enc_rms += v * v;
        enc_rms = std::sqrt(enc_rms / h.size());
        fprintf(stderr, "s3gen: encoder_out rms=%.4f\n", enc_rms);
        fprintf(stderr, "s3gen: spk_proj first 5: [%.4f %.4f %.4f %.4f %.4f]\n", spk_proj[0], spk_proj[1], spk_proj[2],
                spk_proj[3], spk_proj[4]);
    }

    // 4. CFM Euler solver: noise → mel
    // is_meanflow + the resolved step count were determined at function entry
    // (meanflow detected via the s3.fd.tmx.weight mixer tensor). Meanflow uses
    // a linear schedule and no CFG.
    float cfg = is_meanflow ? 0.0f : 0.7f;
    int actual_steps = n_cfm_steps;
    if (ctx->verbosity >= 1 && is_meanflow) {
        fprintf(stderr, "s3gen: meanflow mode (%d steps, linear schedule, no CFG)\n", actual_steps);
    }
    int64_t t_cfm0 = ggml_time_us();
    std::vector<float> mel = cfm_euler_solve(ctx, h, cond, spk_proj, init_noise_cf, T_mel_total, actual_steps, cfg,
                                             is_meanflow, dump_stages);
    ctx->last_perf.t_cfm_us = ggml_time_us() - t_cfm0;
    ctx->last_perf.n_cfm_steps = actual_steps;
    ctx->last_perf.T_mel = T_mel_gen;

    // 5. Extract generated portion (skip prompt region)
    std::vector<float> gen_mel(80 * T_mel_gen);
    for (int b = 0; b < 80; b++) {
        std::memcpy(&gen_mel[b * T_mel_gen], &mel[b * T_mel_total + T_mel_prompt], T_mel_gen * sizeof(float));
    }

    if (dump_stages) {
        float gen_rms = 0, gen_min = 1e30f, gen_max = -1e30f;
        for (auto v : gen_mel) {
            gen_rms += v * v;
            gen_min = std::min(gen_min, v);
            gen_max = std::max(gen_max, v);
        }
        gen_rms = std::sqrt(gen_rms / gen_mel.size());
        fprintf(stderr, "s3gen[dump]: gen_mel (%d, %d) rms=%.4f min=%.4f max=%.4f\n", 80, T_mel_gen, gen_rms, gen_min,
                gen_max);
        fprintf(stderr, "s3gen[dump]: gen_mel (t=0,ch=0..4): ");
        for (int ch = 0; ch < 5; ch++)
            fprintf(stderr, "%.4f ", gen_mel[ch * T_mel_gen + 0]);
        fprintf(stderr, "\n");
    }

    gen_mel_out = std::move(gen_mel);
    if (out_T_mel)
        *out_T_mel = T_mel_gen;
    return true;
}

extern "C" float* chatterbox_s3gen_synthesize_mel(struct chatterbox_s3gen_context* ctx, const int32_t* speech_tokens,
                                                  int n_speech_tokens, const int32_t* prompt_tokens,
                                                  int n_prompt_tokens, const float* prompt_feat, int prompt_feat_len,
                                                  const float* spk_embedding, int n_cfm_steps, int* out_T_mel) {
    if (!ctx || !speech_tokens || n_speech_tokens <= 0 || !out_T_mel)
        return nullptr;
    *out_T_mel = 0;
    std::vector<float> gen_mel;
    if (!chatterbox_s3gen_compute_gen_mel(ctx, speech_tokens, n_speech_tokens, prompt_tokens, n_prompt_tokens,
                                          prompt_feat, prompt_feat_len, spk_embedding, n_cfm_steps, nullptr, 0, gen_mel,
                                          out_T_mel)) {
        return nullptr;
    }
    float* out = (float*)malloc(gen_mel.size() * sizeof(float));
    if (!out)
        return nullptr;
    std::memcpy(out, gen_mel.data(), gen_mel.size() * sizeof(float));
    return out;
}

extern "C" float* chatterbox_s3gen_synthesize_mel_with_noise(
    struct chatterbox_s3gen_context* ctx, const int32_t* speech_tokens, int n_speech_tokens,
    const int32_t* prompt_tokens, int n_prompt_tokens, const float* prompt_feat, int prompt_feat_len,
    const float* spk_embedding, int n_cfm_steps, const float* init_noise_cf, int init_noise_T_total, int* out_T_mel) {
    if (!ctx || !speech_tokens || n_speech_tokens <= 0 || !out_T_mel || !init_noise_cf || init_noise_T_total <= 0)
        return nullptr;
    *out_T_mel = 0;
    std::vector<float> gen_mel;
    if (!chatterbox_s3gen_compute_gen_mel(ctx, speech_tokens, n_speech_tokens, prompt_tokens, n_prompt_tokens,
                                          prompt_feat, prompt_feat_len, spk_embedding, n_cfm_steps, init_noise_cf,
                                          init_noise_T_total, gen_mel, out_T_mel)) {
        return nullptr;
    }
    float* out = (float*)malloc(gen_mel.size() * sizeof(float));
    if (!out)
        return nullptr;
    std::memcpy(out, gen_mel.data(), gen_mel.size() * sizeof(float));
    return out;
}

static void apply_trim_fade(std::vector<float>& wav) {
    const int n_trim = 24000 / 50; // 20 ms = half of a frame
    const int fade_len = 2 * n_trim;
    const int n = std::min<int>((int)wav.size(), fade_len);
    for (int i = 0; i < n; ++i) {
        float mul = 0.0f;
        if (i >= n_trim) {
            const float x = (float)(i - n_trim) / (float)std::max(1, n_trim - 1);
            mul = (std::cos((1.0f - x) * (float)M_PI) + 1.0f) * 0.5f;
        }
        wav[(size_t)i] *= mul;
    }
}

extern "C" float* chatterbox_s3gen_synthesize(struct chatterbox_s3gen_context* ctx, const int32_t* speech_tokens,
                                              int n_speech_tokens, const int32_t* prompt_tokens, int n_prompt_tokens,
                                              const float* prompt_feat, int prompt_feat_len, const float* spk_embedding,
                                              int n_cfm_steps, int* out_n_samples) {
    if (!ctx || !speech_tokens || n_speech_tokens <= 0 || !out_n_samples)
        return nullptr;
    cb_s3gen_bench_stage _bs_total("synthesize_total");
    *out_n_samples = 0;

    std::vector<float> gen_mel;
    int T_mel_gen = 0;
    if (!chatterbox_s3gen_compute_gen_mel(ctx, speech_tokens, n_speech_tokens, prompt_tokens, n_prompt_tokens,
                                          prompt_feat, prompt_feat_len, spk_embedding, n_cfm_steps, nullptr, 0, gen_mel,
                                          &T_mel_gen)) {
        return nullptr;
    }

    // 6. Vocoder: mel → waveform
    const char* dump_env2 = std::getenv("CRISPASR_S3GEN_DUMP");
    bool dump_voc = dump_env2 && dump_env2[0] == '1';
    std::map<std::string, std::vector<float>> voc_dump;
    int64_t t_voc0 = ggml_time_us();
    std::vector<float> wav = hift_vocoder_cpu(ctx, gen_mel, T_mel_gen, nullptr, 0, dump_voc ? &voc_dump : nullptr);
    ctx->last_perf.t_vocoder_us = ggml_time_us() - t_voc0;
    if (dump_voc) {
        // Print per-stage RMS for comparison against reference GGUF
        const char* stage_names[] = {"voc_conv_pre", "voc_ups_0", "voc_rb_0", "voc_ups_1",
                                     "voc_rb_1",     "voc_ups_2", "voc_rb_2", "voc_conv_post"};
        for (auto& sn : stage_names) {
            auto it = voc_dump.find(sn);
            if (it == voc_dump.end())
                continue;
            const auto& d = it->second;
            float rms = 0, mn = 1e30f, mx = -1e30f;
            for (auto v : d) {
                rms += v * v;
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            rms = std::sqrt(rms / d.size());
            fprintf(stderr, "s3gen[voc]: %-16s rms=%.4f min=%.3f max=%.3f\n", sn, rms, mn, mx);
        }
    }
    apply_trim_fade(wav);

    if (ctx->verbosity >= 1) {
        fprintf(stderr, "s3gen: generated %zu samples (%.2f sec @ 24kHz)\n", wav.size(), (float)wav.size() / 24000.0f);
    }

    // Copy to malloc'd buffer
    float* out = (float*)malloc(wav.size() * sizeof(float));
    if (!out)
        return nullptr;
    std::memcpy(out, wav.data(), wav.size() * sizeof(float));
    *out_n_samples = (int)wav.size();
    return out;
}

extern "C" float* chatterbox_s3gen_vocode(struct chatterbox_s3gen_context* ctx, const float* mel_cf, int T_mel,
                                          int* out_n_samples) {
    return chatterbox_s3gen_vocode_with_source_stft(ctx, mel_cf, T_mel, nullptr, 0, out_n_samples);
}

extern "C" float* chatterbox_s3gen_vocode_with_source_stft(struct chatterbox_s3gen_context* ctx, const float* mel_cf,
                                                           int T_mel, const float* source_stft_cf, int T_src,
                                                           int* out_n_samples) {
    if (!ctx || !mel_cf || T_mel <= 0 || !out_n_samples)
        return nullptr;
    *out_n_samples = 0;

    std::vector<float> mel(mel_cf, mel_cf + 80 * T_mel);
    std::vector<float> wav = hift_vocoder_cpu(ctx, mel, T_mel, source_stft_cf, T_src);
    apply_trim_fade(wav);

    if (wav.empty())
        return nullptr;
    float* out = (float*)malloc(wav.size() * sizeof(float));
    std::memcpy(out, wav.data(), wav.size() * sizeof(float));
    *out_n_samples = (int)wav.size();
    return out;
}

extern "C" float* chatterbox_s3gen_vocode_dump(struct chatterbox_s3gen_context* ctx, const float* mel_cf, int T_mel,
                                               int* out_n_samples, const char** stage_names, float** stage_data,
                                               int* stage_sizes, int n_stages) {
    return chatterbox_s3gen_vocode_dump_with_source_stft(ctx, mel_cf, T_mel, nullptr, 0, out_n_samples, stage_names,
                                                         stage_data, stage_sizes, n_stages);
}

extern "C" float* chatterbox_s3gen_vocode_dump_with_source_stft(struct chatterbox_s3gen_context* ctx,
                                                                const float* mel_cf, int T_mel,
                                                                const float* source_stft_cf, int T_src,
                                                                int* out_n_samples, const char** stage_names,
                                                                float** stage_data, int* stage_sizes, int n_stages) {
    if (!ctx || !mel_cf || T_mel <= 0 || !out_n_samples)
        return nullptr;
    *out_n_samples = 0;

    std::map<std::string, std::vector<float>> dump;
    std::vector<float> mel(mel_cf, mel_cf + 80 * T_mel);
    std::vector<float> wav = hift_vocoder_cpu(ctx, mel, T_mel, source_stft_cf, T_src, &dump);
    apply_trim_fade(wav);

    // Fill caller's stage arrays
    for (int i = 0; i < n_stages; i++) {
        auto it = dump.find(stage_names[i]);
        if (it != dump.end()) {
            stage_sizes[i] = (int)it->second.size();
            stage_data[i] = (float*)malloc(it->second.size() * sizeof(float));
            std::memcpy(stage_data[i], it->second.data(), it->second.size() * sizeof(float));
        } else {
            stage_sizes[i] = 0;
            stage_data[i] = nullptr;
        }
    }

    if (wav.empty())
        return nullptr;
    float* out = (float*)malloc(wav.size() * sizeof(float));
    std::memcpy(out, wav.data(), wav.size() * sizeof(float));
    *out_n_samples = (int)wav.size();
    return out;
}

extern "C" float* chatterbox_s3gen_hift_from_conv_post(const float* stft_cf, int T_stft, int T_mel,
                                                       int* out_n_samples) {
    if (!stft_cf || T_stft <= 0 || T_mel <= 0 || !out_n_samples) {
        return nullptr;
    }
    *out_n_samples = 0;
    const char* env = std::getenv("CRISPASR_HIFT_FULL_IDFT");
    const bool full_idft = env && (env[0] == '1' || env[0] == 'y' || env[0] == 'Y');
    std::vector<float> wav = hift_pcm_from_conv_post_impl(stft_cf, T_stft, T_mel, full_idft);
    apply_trim_fade(wav);
    if (wav.empty()) {
        return nullptr;
    }
    float* out = (float*)malloc(wav.size() * sizeof(float));
    if (!out) {
        return nullptr;
    }
    std::memcpy(out, wav.data(), wav.size() * sizeof(float));
    *out_n_samples = (int)wav.size();
    return out;
}

extern "C" void chatterbox_s3gen_pcm_free(float* pcm) {
    free(pcm);
}

extern "C" void chatterbox_s3gen_free(struct chatterbox_s3gen_context* ctx) {
    delete ctx;
}

extern "C" int chatterbox_s3gen_get_perf(const struct chatterbox_s3gen_context* ctx,
                                         struct chatterbox_s3gen_perf* out) {
    if (!ctx || !out)
        return 0;
    out->t_encoder_us = ctx->last_perf.t_encoder_us;
    out->t_cfm_us = ctx->last_perf.t_cfm_us;
    out->t_vocoder_us = ctx->last_perf.t_vocoder_us;
    out->n_cfm_steps = ctx->last_perf.n_cfm_steps;
    out->T_mel = ctx->last_perf.T_mel;
    return 1;
}

// ---------------------------------------------------------------------------
// S3Tokenizer V2 — public C ABI (module 3 of native voice clone).
// ---------------------------------------------------------------------------

extern "C" int32_t* chatterbox_s3gen_tokenize_pcm(struct chatterbox_s3gen_context* ctx, const float* pcm_16k,
                                                  int n_samples, int max_tokens, int* out_n_tokens) {
    if (!ctx || !pcm_16k || n_samples <= 0 || !out_n_tokens) {
        if (out_n_tokens)
            *out_n_tokens = 0;
        return nullptr;
    }
    auto toks = chatterbox_s3tok::tokenize(ctx->s3tok, ctx->sched, ctx->compute_meta, pcm_16k, n_samples, max_tokens);
    if (toks.empty()) {
        *out_n_tokens = 0;
        return nullptr;
    }
    int32_t* r = (int32_t*)malloc(toks.size() * sizeof(int32_t));
    if (!r) {
        *out_n_tokens = 0;
        return nullptr;
    }
    std::memcpy(r, toks.data(), toks.size() * sizeof(int32_t));
    *out_n_tokens = (int)toks.size();
    return r;
}

extern "C" float* chatterbox_s3gen_dump_s3tok_log_mel(struct chatterbox_s3gen_context* ctx, const float* pcm_16k,
                                                      int n_samples, int* out_T) {
    if (!ctx || !pcm_16k || n_samples <= 0 || !out_T)
        return nullptr;
    int T = 0;
    auto mel = chatterbox_s3tok::compute_log_mel(pcm_16k, n_samples, T);
    if (mel.empty() || T <= 0) {
        *out_T = 0;
        return nullptr;
    }
    float* r = (float*)malloc(mel.size() * sizeof(float));
    if (!r)
        return nullptr;
    std::memcpy(r, mel.data(), mel.size() * sizeof(float));
    *out_T = T;
    return r;
}

extern "C" float* chatterbox_s3gen_dump_s3tok_proj_down(struct chatterbox_s3gen_context* ctx, const float* pcm_16k,
                                                        int n_samples, int max_tokens, int* out_T_tok) {
    if (!ctx || !pcm_16k || n_samples <= 0 || !out_T_tok)
        return nullptr;
    int T = 0;
    auto mel = chatterbox_s3tok::compute_log_mel(pcm_16k, n_samples, T);
    if (mel.empty() || T <= 0) {
        *out_T_tok = 0;
        return nullptr;
    }
    int T_tok = 0;
    auto proj =
        chatterbox_s3tok::encode_to_proj(ctx->s3tok, ctx->sched, ctx->compute_meta, mel.data(), T, max_tokens, T_tok);
    if (proj.empty() || T_tok <= 0) {
        *out_T_tok = 0;
        return nullptr;
    }
    float* r = (float*)malloc(proj.size() * sizeof(float));
    if (!r)
        return nullptr;
    std::memcpy(r, proj.data(), proj.size() * sizeof(float));
    *out_T_tok = T_tok;
    return r;
}

extern "C" float* chatterbox_s3gen_dump_campplus_fbank(struct chatterbox_s3gen_context* ctx, const float* pcm_16k,
                                                       int n_samples, int* out_T) {
    if (!ctx || !pcm_16k || n_samples <= 0 || !out_T)
        return nullptr;
    int T = 0;
    auto fb = chatterbox_campplus::compute_fbank(pcm_16k, n_samples, T);
    if (fb.empty() || T <= 0) {
        *out_T = 0;
        return nullptr;
    }
    float* r = (float*)malloc(fb.size() * sizeof(float));
    if (!r)
        return nullptr;
    std::memcpy(r, fb.data(), fb.size() * sizeof(float));
    *out_T = T;
    return r;
}

extern "C" float* chatterbox_s3gen_dump_campplus_xvector(struct chatterbox_s3gen_context* ctx, const float* pcm_16k,
                                                         int n_samples) {
    if (!ctx || !pcm_16k || n_samples <= 0)
        return nullptr;
    ctx->campplus_cache.n_threads = ctx->n_threads;
    auto emb = chatterbox_campplus::embed_speaker(ctx->campplus, ctx->campplus_cache, pcm_16k, n_samples);
    if (emb.size() != 192)
        return nullptr;
    float* r = (float*)malloc(192 * sizeof(float));
    if (!r)
        return nullptr;
    std::memcpy(r, emb.data(), 192 * sizeof(float));
    return r;
}

extern "C" float* chatterbox_s3gen_dump_encoder_out(struct chatterbox_s3gen_context* ctx, const int32_t* speech_tokens,
                                                    int n_speech_tokens, const int32_t* prompt_tokens,
                                                    int n_prompt_tokens, int* out_T_mel) {
    if (out_T_mel)
        *out_T_mel = 0;
    if (!ctx || !speech_tokens || n_speech_tokens <= 0)
        return nullptr;
    const int32_t* pt = (n_prompt_tokens > 0) ? prompt_tokens : nullptr;
    const int npt = (n_prompt_tokens > 0) ? n_prompt_tokens : 0;
    std::vector<float> h_cf = run_conformer_encoder(ctx, speech_tokens, n_speech_tokens, pt, npt);
    if (h_cf.empty())
        return nullptr;
    const int T_mel = (n_prompt_tokens + n_speech_tokens) * 2;
    if (out_T_mel)
        *out_T_mel = T_mel;
    auto* buf = (float*)std::malloc(h_cf.size() * sizeof(float));
    if (!buf)
        return nullptr;
    std::memcpy(buf, h_cf.data(), h_cf.size() * sizeof(float));
    return buf;
}

extern "C" float* chatterbox_s3gen_dump_prompt_feat_24k(struct chatterbox_s3gen_context* ctx, const float* pcm_24k,
                                                        int n_samples, int max_samples, int* out_T_mel) {
    if (!ctx || !pcm_24k || n_samples <= 0 || !out_T_mel)
        return nullptr;
    int T_mel = 0;
    auto mel = chatterbox_campplus::compute_prompt_feat_24k(pcm_24k, n_samples, max_samples, T_mel, ctx->n_threads);
    if (mel.empty() || T_mel <= 0) {
        *out_T_mel = 0;
        return nullptr;
    }
    float* r = (float*)malloc(mel.size() * sizeof(float));
    if (!r)
        return nullptr;
    std::memcpy(r, mel.data(), mel.size() * sizeof(float));
    *out_T_mel = T_mel;
    return r;
}

extern "C" float* chatterbox_s3gen_dump_s3tok_tokens(struct chatterbox_s3gen_context* ctx, const float* pcm_16k,
                                                     int n_samples, int max_tokens, int* out_T_tok) {
    if (!ctx || !pcm_16k || n_samples <= 0 || !out_T_tok)
        return nullptr;
    auto toks = chatterbox_s3tok::tokenize(ctx->s3tok, ctx->sched, ctx->compute_meta, pcm_16k, n_samples, max_tokens);
    if (toks.empty()) {
        *out_T_tok = 0;
        return nullptr;
    }
    // F32 output to match the GGUF reference archive's single-dtype contract.
    float* r = (float*)malloc(toks.size() * sizeof(float));
    if (!r)
        return nullptr;
    for (size_t i = 0; i < toks.size(); i++)
        r[i] = (float)toks[i];
    *out_T_tok = (int)toks.size();
    return r;
}
