// src/core/attention.h — shared multi-head attention helpers (header-only).
//
// Replaces the Q/K/V-projection + reshape + RoPE + GQA-expand + flash-attn +
// output-projection block that every LLM-based model in src/ has 1–2 copies
// of. The helper is header-only so the compiler inlines it straight into
// each caller, producing the exact same ggml op sequence as the original
// inline code and preserving bit-identical graph execution.
//
// Scope of the initial version (this commit):
//
//   core_attn::llama_self_attn_kv()  — the classic Llama / Mistral LLM
//     attention block: RMSNorm weights applied by caller, no biases on
//     Q/K/V/O, NEOX RoPE, optional GQA expansion, ggml_flash_attn_ext with
//     a caller-supplied causal-or-sliding-window mask, reshape + output
//     projection. Used by voxtral, voxtral4b, qwen3 (without Q/K norm),
//     and granite LLM decoders.
//
// Follow-up variants (to be added when their first consumer migrates):
//
//   * post-projection Q/K RMSNorm (qwen3)
//   * separate audio-encoder variant with biases + no RoPE (voxtral audio)
//   * adaptive scale / residual_multiplier (granite µP)
//   * KV-cache lookup that returns a (K, V) pair instead of taking
//     pre-permuted inputs (needed when KV cache is stored in a different
//     layout than (head_dim, T, n_heads))
//
// This staged approach keeps the first commit narrow and verifiable. Every
// new caller either fits the existing helper or adds a new sibling helper
// with its own regression test.

#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Declared in ggml-backend-impl.h, which is not on the public include path,
// but the symbol is GGML_API-exported by the ggml backend library. Returns
// true iff the backend performed a direct device-to-device tensor copy
// (GH #161 — used to pick the KV-snapshot storage mode below).
extern "C" bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor* src, struct ggml_tensor* dst);

namespace core_attn {

// PLAN #60e: KV cache dtype selection from `CRISPASR_KV_QUANT`.
//
// Default returns `GGML_TYPE_F16` so any backend that calls this in
// its `*_kv_init` is bit-identical to legacy behaviour until the user
// opts in. Recognised values: `f16` (default), `q8_0`, `q4_0`. Anything
// else logs a warning to stderr and falls back to F16.
//
// Pairs with the `core_attn::kv_self_attn` write- and read-path
// quant-safety: when the cache type is quantised, the helper switches
// to `ggml_set_rows` for the write (vs `ggml_cpy` for F16, which
// requires contig dst that quant slices never satisfy) and uses
// `ggml_cast(...,F32)` to dequantise on read (CPU-backend safe; F16
// would be metal-only).
//
// `backend_tag` is the prefix on the warning line so a misconfigured
// env var points at a specific backend rather than a generic message.
// Parse a single KV-quant string. Internal helper.
inline ggml_type kv_dtype_parse(const char* s, const char* backend_tag, const char* env_name, ggml_type fallback) {
    if (!s || !*s)
        return fallback;
    if (std::strcmp(s, "f16") == 0 || std::strcmp(s, "F16") == 0)
        return GGML_TYPE_F16;
    if (std::strcmp(s, "f32") == 0 || std::strcmp(s, "F32") == 0)
        return GGML_TYPE_F32;
    if (std::strcmp(s, "q8_0") == 0 || std::strcmp(s, "Q8_0") == 0)
        return GGML_TYPE_Q8_0;
    if (std::strcmp(s, "q4_0") == 0 || std::strcmp(s, "Q4_0") == 0)
        return GGML_TYPE_Q4_0;
    // q4_1 / q5_0 / q5_1 are block-32 like q4_0 and q8_0, and every backend
    // that matters implements both halves of the cache round-trip for them:
    // `ggml_set_rows` F32->X (CPU via from_float, Metal via kernel_set_rows_q32)
    // and `ggml_cpy` X->F32 for the dequant-on-read. Accepting them is not a
    // new code path, only a wider parse.
    //
    // They used to fall through to the warning below and be silently served as
    // F16. That is worse than it sounds: it makes a narrowing table LIE. An
    // ark-asr empty-transcript hunt was narrowed as "q4_1/q5_0/q5_1 all fine,
    // only q8_0 empty", which reads like a q8_0-specific defect — but those
    // three arms were never quantised at all, so the only real comparison was
    // q4_0 against q8_0. (The true cause was neither: the ark prompt was
    // missing upstream's instruction text. See PLAN.md.) A knob that quietly
    // does something else turns a measurement into a guess.
    if (std::strcmp(s, "q4_1") == 0 || std::strcmp(s, "Q4_1") == 0)
        return GGML_TYPE_Q4_1;
    if (std::strcmp(s, "q5_0") == 0 || std::strcmp(s, "Q5_0") == 0)
        return GGML_TYPE_Q5_0;
    if (std::strcmp(s, "q5_1") == 0 || std::strcmp(s, "Q5_1") == 0)
        return GGML_TYPE_Q5_1;
    // Still reachable for k-quants (q4_k, q6_k, …): their 256-element blocks
    // cannot tile a head_dim-wide row on the usual 64/80/128 head dims, and
    // ggml has no set_rows path for them. Falling back to F16 is right; saying
    // so is the point.
    std::fprintf(stderr, "%s: %s='%s' is not a supported KV cache type, using f16 instead\n", backend_tag, env_name, s);
    return GGML_TYPE_F16;
}

inline ggml_type kv_dtype_from_env(const char* backend_tag) {
    return kv_dtype_parse(std::getenv("CRISPASR_KV_QUANT"), backend_tag, "CRISPASR_KV_QUANT", GGML_TYPE_F16);
}

// Asymmetric K/V cache types. PLAN #69e — llama.cpp-style independent
// `--cache-type-k` / `--cache-type-v`. The two halves of the KV cache
// have very different sensitivity profiles:
//
//   * V quantises down well: it gets used as `softmax(QK^T) · V`, where
//     softmax already concentrates probability mass and per-element
//     errors get averaged across attended positions. q4_0 V is usually
//     indistinguishable from F16.
//   * K is the fragile half: errors in `QK^T / sqrt(d)` distort *which*
//     positions get attended to (the softmax exponentiates errors).
//     K typically wants q8_0 or higher for the same PPL floor.
//
// Common llama.cpp recipe is `-ctk q8_0 -ctv q4_0`, ~40 % KV memory
// savings vs symmetric Q8_0 with PPL barely moved on Llama-class
// models. The legacy CRISPASR_KV_QUANT remains the default for both
// halves; the per-half overrides take precedence.
struct kv_dtype_pair {
    ggml_type k;
    ggml_type v;
};

inline kv_dtype_pair kv_dtype_pair_from_env(const char* backend_tag) {
    const ggml_type both = kv_dtype_from_env(backend_tag);
    const ggml_type k = kv_dtype_parse(std::getenv("CRISPASR_KV_QUANT_K"), backend_tag, "CRISPASR_KV_QUANT_K", both);
    const ggml_type v = kv_dtype_parse(std::getenv("CRISPASR_KV_QUANT_V"), backend_tag, "CRISPASR_KV_QUANT_V", both);
    return {k, v};
}

// PLAN #69b — pick the backend on which to allocate the KV cache.
// Default: same backend as the model weights (`gpu_backend`). When
// `CRISPASR_KV_ON_CPU=1` is set, allocate on `cpu_backend` instead so
// users with very long context + tight VRAM can spill the cache to
// system RAM. The cost is per-step GPU↔CPU copy of the KV slice, which
// is typically slower than just running with `CRISPASR_KV_QUANT=q4_0`
// to fit KV in VRAM — try KV_QUANT first.
//
// `backend_tag` is the prefix on the warning line. Returns gpu_backend
// when neither offload is requested, cpu_backend when it is.
inline ggml_backend_t kv_backend_from_env(ggml_backend_t gpu_backend, ggml_backend_t cpu_backend,
                                          const char* backend_tag) {
    const char* s = std::getenv("CRISPASR_KV_ON_CPU");
    if (!s || !*s || std::strcmp(s, "0") == 0)
        return gpu_backend;
    if (!cpu_backend) {
        std::fprintf(stderr, "%s: CRISPASR_KV_ON_CPU=%s requested but no CPU backend available, falling back to GPU\n",
                     backend_tag, s);
        return gpu_backend;
    }
    return cpu_backend;
}

// GH #161 — on-device KV-cache snapshot for branched beam search.
//
// `core_beam_decode::run_with_probs_branched` snapshots and restores the
// decoder's KV cache once per surviving beam per step. The original
// per-backend lambdas did this through host memory
// (`ggml_backend_tensor_get` → std::vector → `ggml_backend_tensor_set`),
// which on a GPU backend means a full KV round-trip over PCIe *plus* a
// blocking device synchronize on every copy. With the default beam_size=5
// that is ~B×(K+V) bytes of GPU↔CPU traffic per decode step — the bulk of
// the #161 cohere regression (one core pegged in a sync-spin, time spent
// entirely outside the profiled compute).
//
// `kv_snapshot_pool` instead keeps the snapshot resident on the *same*
// buffer type as the cache, so save/restore are device-to-device blits with
// no host transfer and no sync-to-host. It snapshots an arbitrary list of
// live tensors, so it serves both the single `kv_k`/`kv_v` layout (cohere,
// canary, kyutai_stt, omniasr) and the per-layer `kv.k[il]`/`kv.v[il]`
// layout (moonshine).
//
// Allocating a fresh backend buffer per snapshot is itself expensive on a
// GPU backend (MTLBuffer creation / cudaMalloc can synchronize the device),
// and beam search saves O(B) snapshots *per step*. The pool therefore
// recycles slots: at most ~beam_size+1 snapshots are ever live at once, so
// after the first few steps every `save` reuses an idle slot.
//
// Two storage modes, chosen once from whether the cache backend supports a
// direct device-to-device tensor copy:
//   * DEVICE — discrete-VRAM backends (CUDA, Vulkan, ROCm). The snapshot
//     lives in VRAM and save/restore are on-device blits: no PCIe transfer,
//     no sync-to-host. This is the path that fixes #161.
//   * HOST   — unified-memory / CPU backends (Metal, CPU), where the cache
//     is already host-addressable and an on-device blit isn't implemented
//     (and `ggml_backend_tensor_copy` would silently round-trip through a
//     freshly malloc'd staging buffer). Here we snapshot into a recycled
//     host buffer, identical cost to the original code minus the per-step
//     allocation churn.
struct kv_snapshot {
    ggml_backend_buffer_t buf = nullptr;    // DEVICE mode (all tensors packed here)
    ggml_context* meta = nullptr;           // DEVICE mode
    std::vector<ggml_tensor*> dev;          // DEVICE mode: per-source snapshot tensor
    std::vector<std::vector<uint8_t>> host; // HOST mode: per-source snapshot bytes
    bool in_use = false;
};

struct kv_snapshot_pool {
    std::vector<ggml_tensor*> live; // tensors to snapshot, in order
    enum { UNKNOWN, DEVICE, HOST } mode = UNKNOWN;
    std::vector<kv_snapshot*> slots;

    explicit kv_snapshot_pool(std::vector<ggml_tensor*> tensors) : live(std::move(tensors)) {}
    kv_snapshot_pool(ggml_tensor* k, ggml_tensor* v) : live{k, v} {}
    kv_snapshot_pool(const kv_snapshot_pool&) = delete;
    kv_snapshot_pool& operator=(const kv_snapshot_pool&) = delete;

    ~kv_snapshot_pool() {
        for (kv_snapshot* s : slots) {
            if (s->buf)
                ggml_backend_buffer_free(s->buf);
            if (s->meta)
                ggml_free(s->meta);
            delete s;
        }
    }

    void alloc_device(kv_snapshot* s) {
        const ggml_init_params ip = {ggml_tensor_overhead() * (live.size() + 1) + 256, nullptr, /*no_alloc=*/true};
        s->meta = ggml_init(ip);
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(live[0]->buffer);
        // Size by the buffer type's alloc size, not ggml_nbytes: they differ on
        // CUDA for quantized tensors (row padding for MMQ), and
        // ggml_backend_tensor_alloc() asserts against the former. KV snapshots
        // are F16/F32 today so the two agree, but sizing one way and allocating
        // the other is the exact bug that made moonshine abort at load — no
        // reason to leave the same shape here waiting for a quantized cache.
        size_t total = 0;
        for (ggml_tensor* t : live)
            total += ggml_backend_buft_get_alloc_size(buft, t);
        s->buf = ggml_backend_buft_alloc_buffer(buft, total);
        char* base = (char*)ggml_backend_buffer_get_base(s->buf);
        size_t off = 0;
        s->dev.resize(live.size());
        for (size_t i = 0; i < live.size(); i++) {
            s->dev[i] = ggml_new_tensor(s->meta, live[i]->type, GGML_MAX_DIMS, live[i]->ne);
            ggml_backend_tensor_alloc(s->buf, s->dev[i], base + off);
            off += ggml_backend_buft_get_alloc_size(buft, live[i]);
        }
    }

    void free_device(kv_snapshot* s) {
        if (s->buf)
            ggml_backend_buffer_free(s->buf);
        if (s->meta)
            ggml_free(s->meta);
        s->buf = nullptr;
        s->meta = nullptr;
        s->dev.clear();
    }

    kv_snapshot* save() {
        kv_snapshot* s = nullptr;
        for (kv_snapshot* slot : slots) {
            if (!slot->in_use) {
                s = slot;
                break;
            }
        }
        const bool fresh = (s == nullptr);
        if (fresh) {
            s = new kv_snapshot();
            slots.push_back(s);
        }
        s->in_use = true;

        // Decide the storage mode the first time we see a real copy: try a
        // device-to-device blit; if the backend can't do it, fall back to a
        // host snapshot for this and every subsequent slot.
        if (mode == UNKNOWN) {
            alloc_device(s);
            bool ok = true;
            for (size_t i = 0; i < live.size(); i++)
                ok = ok && ggml_backend_buffer_copy_tensor(live[i], s->dev[i]);
            if (ok) {
                mode = DEVICE;
                return s;
            }
            mode = HOST;
            free_device(s);
        }

        if (mode == DEVICE) {
            if (fresh)
                alloc_device(s);
            for (size_t i = 0; i < live.size(); i++)
                ggml_backend_buffer_copy_tensor(live[i], s->dev[i]);
        } else {
            s->host.resize(live.size());
            for (size_t i = 0; i < live.size(); i++) {
                s->host[i].resize(ggml_nbytes(live[i]));
                ggml_backend_tensor_get(live[i], s->host[i].data(), 0, s->host[i].size());
            }
        }
        return s;
    }

    void restore(const kv_snapshot* s) {
        if (mode == DEVICE) {
            for (size_t i = 0; i < live.size(); i++)
                ggml_backend_buffer_copy_tensor(s->dev[i], live[i]);
        } else {
            for (size_t i = 0; i < live.size(); i++)
                ggml_backend_tensor_set(live[i], s->host[i].data(), 0, s->host[i].size());
        }
    }

    void release(kv_snapshot* s) {
        if (s)
            s->in_use = false;
    }
};

// PLAN #73 — quant-safe per-step KV cache write. Replaces the inline
// `ggml_cpy(K_perm, ggml_view_4d(kv_k, …))` pattern that several
// backends use (canary, cohere, kyutai_stt, …). Works for any cache
// dtype: F16 / F32 take the strided-view + ggml_cpy path (preserved
// for bit-exactness with the legacy code), Q8_0 / Q4_0 take a
// ggml_set_rows path keyed by a runtime indices tensor.
//
// Caller responsibilities:
//   * `K_perm` / `V_perm` shape: [head_dim, T, n_kv_heads], i.e.
//     already permuted from the QKV layout into cache layout.
//   * `kv_k` / `kv_v` shape: [head_dim, max_ctx, n_kv_heads, n_layers].
//   * `indices` is an I32 tensor of length T containing the cache
//     positions to write to (typically `[n_past, n_past+T)` — the
//     same tensor used as RoPE positions). Required for quant cache;
//     may be nullptr for F16/F32 (the fast static-offset path will
//     be used).
//
// Adds the K and V writes to `gf` via ggml_build_forward_expand. The
// returned bool is informational: true if the quant path was taken,
// false for the F16 fast path.
inline bool kv_cache_write(ggml_context* ctx, ggml_cgraph* gf, ggml_tensor* K_perm, ggml_tensor* V_perm,
                           ggml_tensor* kv_k, ggml_tensor* kv_v, int layer_idx, int n_past, int T,
                           ggml_tensor* indices) {
    const bool quant_k = ggml_is_quantized(kv_k->type);
    const bool quant_v = ggml_is_quantized(kv_v->type);
    const bool quant_any = quant_k || quant_v;

    if (!quant_any) {
        // Legacy F16/F32 path: strided view + ggml_cpy. Bit-identical
        // to the inline code that callers used to have.
        const int hd = (int)kv_k->ne[0];
        const int nh = (int)kv_k->ne[2];
        ggml_tensor* k_dst = ggml_view_4d(ctx, kv_k, hd, T, nh, 1, kv_k->nb[1], kv_k->nb[2], kv_k->nb[3],
                                          (size_t)layer_idx * kv_k->nb[3] + (size_t)n_past * kv_k->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, K_perm, k_dst));
        ggml_tensor* v_dst = ggml_view_4d(ctx, kv_v, hd, T, nh, 1, kv_v->nb[1], kv_v->nb[2], kv_v->nb[3],
                                          (size_t)layer_idx * kv_v->nb[3] + (size_t)n_past * kv_v->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, V_perm, v_dst));
        return false;
    }

    // Quant path: ggml_set_rows expects rows along ne[0] of the dst.
    // The cache layout is [hd, max_ctx, n_kv, n_layers]; rows are along
    // max_ctx (dim 1). So we view the layer slice as [hd, max_ctx, nh],
    // then ggml_set_rows writes T rows at positions given by `indices`.
    GGML_ASSERT(indices && "kv_cache_write: quant cache requires indices tensor");
    const int hd = (int)kv_k->ne[0];
    const int nh = (int)kv_k->ne[2];
    ggml_tensor* k_layer =
        ggml_view_3d(ctx, kv_k, hd, (int)kv_k->ne[1], nh, kv_k->nb[1], kv_k->nb[2], (size_t)layer_idx * kv_k->nb[3]);
    ggml_tensor* v_layer =
        ggml_view_3d(ctx, kv_v, hd, (int)kv_v->ne[1], nh, kv_v->nb[1], kv_v->nb[2], (size_t)layer_idx * kv_v->nb[3]);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_layer, K_perm, indices));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_layer, V_perm, indices));
    (void)n_past; // unused on quant path; indices carries position info
    return true;
}

// Parameters that differ from call to call. Everything here is a plain
// value type so the compiler can inline the caller's constants into the
// helper's ggml_* op chain.
struct LlamaSelfAttnParams {
    int n_heads;    // query heads (== n_kv_heads for MHA)
    int n_kv_heads; // key/value heads; with GQA, n_heads / n_kv_heads > 1
    int head_dim;   // per-head dimension
    int n_kv_grp;   // == n_heads / n_kv_heads (caller precomputes)
    int n_ctx_orig; // rope n_ctx_orig (usually llm_max_pos)
    float rope_theta;
    float attn_scale; // usually 1 / sqrt(head_dim); pass explicitly
};

// Llama / Mistral-style self-attention with optional GQA, NEOX RoPE, and
// ggml_flash_attn_ext.
//
// Inputs:
//   x              [d_model, T]  — RMSNormed input for this layer (the
//                                   caller does the norm + the learned
//                                   scale multiplication)
//   q_w,k_w,v_w    Q/K/V weight tensors (no biases in the LLM case)
//   o_w            output projection weight
//   positions      [T]           — RoPE position ids
//   mask           [ctx, T] F16  — causal / sliding-window mask or nullptr
//                                   for no-mask (voxtral audio case)
//
// Output:
//   attn           [d_model, T]  — post-output-projection tensor. The
//                                   caller adds it to the residual.
// Fused QKV variant: if qkv_w is non-null, do a single matmul and split.
// qkv_w shape: [d_model, n_q*hd + 2*n_kv*hd] — concatenated Q, K, V weights.
// Falls back to 3 separate matmuls when qkv_w is null (backward compat).
static inline ggml_tensor* llama_self_attn(ggml_context* ctx, ggml_tensor* x, ggml_tensor* q_w, ggml_tensor* k_w,
                                           ggml_tensor* v_w, ggml_tensor* o_w, ggml_tensor* positions,
                                           ggml_tensor* mask, const LlamaSelfAttnParams& p,
                                           ggml_tensor* qkv_w = nullptr) {
    const int hd = p.head_dim;
    const int n_q = p.n_heads;
    const int n_kv = p.n_kv_heads;
    const int n_ctx = p.n_ctx_orig;
    const int grp = p.n_kv_grp;

    ggml_tensor* Q;
    ggml_tensor* K;
    ggml_tensor* V;

    if (qkv_w) {
        // Single fused matmul: one mul_mat instead of three.
        // qkv_w: [d_model, q_dim + k_dim + v_dim]
        // Output: [q_dim + k_dim + v_dim, T]
        ggml_tensor* qkv = ggml_mul_mat(ctx, qkv_w, x);
        const int q_dim = n_q * hd;
        const int kv_dim = n_kv * hd;
        const int T = (int)x->ne[1];
        // Split along ne[0]: Q=[0..q_dim), K=[q_dim..q_dim+kv_dim), V=[q_dim+kv_dim..)
        Q = ggml_view_2d(ctx, qkv, q_dim, T, qkv->nb[1], 0);
        K = ggml_view_2d(ctx, qkv, kv_dim, T, qkv->nb[1], q_dim * ggml_type_size(qkv->type));
        V = ggml_view_2d(ctx, qkv, kv_dim, T, qkv->nb[1], (q_dim + kv_dim) * ggml_type_size(qkv->type));
    } else {
        // Standard 3 separate matmuls (backward compat).
        Q = ggml_mul_mat(ctx, q_w, x);
        K = ggml_mul_mat(ctx, k_w, x);
        V = ggml_mul_mat(ctx, v_w, x);
    }

    // T is the time dim of x; ggml stores [d_model, T] as ne = [d_model, T].
    const int T = (int)x->ne[1];

    Q = ggml_reshape_3d(ctx, Q, hd, n_q, T);
    K = ggml_reshape_3d(ctx, K, hd, n_kv, T);
    V = ggml_reshape_3d(ctx, V, hd, n_kv, T);

    // NEOX RoPE on Q and K. Same args as the original inline code in
    // voxtral / voxtral4b / qwen3 / granite LLM blocks.
    Q = ggml_rope_ext(ctx, Q, positions, /*freq_factors*/ nullptr, hd, GGML_ROPE_TYPE_NEOX, n_ctx, p.rope_theta,
                      /*freq_scale*/ 1.0f, /*ext_factor*/ 0.0f,
                      /*attn_factor*/ 1.0f, /*beta_fast*/ 32.0f, /*beta_slow*/ 1.0f);
    K = ggml_rope_ext(ctx, K, positions, nullptr, hd, GGML_ROPE_TYPE_NEOX, n_ctx, p.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f,
                      1.0f);

    // GQA expansion: replicate each KV head `grp` times along a new dim so
    // K/V have n_heads rows instead of n_kv_heads, then flatten back.
    if (grp > 1) {
        ggml_tensor* K4 = ggml_reshape_4d(ctx, K, hd, 1, n_kv, T);
        ggml_tensor* V4 = ggml_reshape_4d(ctx, V, hd, 1, n_kv, T);
        K4 = ggml_repeat_4d(ctx, K4, hd, grp, n_kv, T);
        V4 = ggml_repeat_4d(ctx, V4, hd, grp, n_kv, T);
        K = ggml_cont(ctx, ggml_reshape_3d(ctx, K4, hd, n_q, T));
        V = ggml_cont(ctx, ggml_reshape_3d(ctx, V4, hd, n_q, T));
    }

    // Permute to flash-attention layout: (head_dim, T, n_heads).
    Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
    K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
    V = ggml_cont(ctx, ggml_permute(ctx, V, 0, 2, 1, 3));

    // Flash attention. Output shape = (head_dim, n_heads, T, 1).
    ggml_tensor* attn =
        ggml_flash_attn_ext(ctx, Q, K, V, mask, p.attn_scale, /*max_bias*/ 0.0f, /*logit_softcap*/ 0.0f);

    // Back to (d_model, T).
    attn = ggml_reshape_2d(ctx, attn, hd * n_q, T);

    // Output projection (no bias).
    return ggml_mul_mat(ctx, o_w, attn);
}

// ---------------------------------------------------------------------------
// Encoder self-attention — biased Q/K/V/O projections, optional RoPE.
//
// Covers architectures like the Whisper audio encoder (voxtral 3B) and the
// causal RoPE+SwiGLU audio encoder (voxtral4b). Key differences from the
// LLM llama_self_attn():
//   - Q, K, V, O projections can each have an optional bias (nullptr = skip)
//   - RoPE is optional: pass positions == nullptr to skip
//   - GQA expansion is included for architectures that use it
//
// The caller still handles the pre-attention norm and post-attention
// residual add.
// ---------------------------------------------------------------------------

struct EncoderSelfAttnParams {
    int n_heads;    // query heads
    int n_kv_heads; // key/value heads (usually == n_heads for encoders)
    int head_dim;
    int n_kv_grp;     // n_heads / n_kv_heads (1 for MHA)
    float attn_scale; // usually 1/sqrt(head_dim)
    // RoPE params (only used when positions != nullptr)
    int n_ctx_orig;
    float rope_theta;
    // When true (default), wrap ggml_permute() in ggml_cont() before
    // flash_attn_ext. voxtral 3B needs this; voxtral4b does not (its
    // encoder was written without cont and changing it would alter the
    // ggml graph structure). Set to false for voxtral4b compatibility.
    bool permute_cont = true;
};

static inline ggml_tensor* encoder_self_attn(ggml_context* ctx, ggml_tensor* x, ggml_tensor* q_w, ggml_tensor* q_b,
                                             ggml_tensor* k_w, ggml_tensor* k_b, ggml_tensor* v_w, ggml_tensor* v_b,
                                             ggml_tensor* o_w, ggml_tensor* o_b, ggml_tensor* positions,
                                             ggml_tensor* mask, const EncoderSelfAttnParams& p) {
    const int hd = p.head_dim;
    const int n_q = p.n_heads;
    const int n_kv = p.n_kv_heads;
    const int grp = p.n_kv_grp;
    const int T = (int)x->ne[1];

    // Q/K/V projections with optional biases.
    ggml_tensor* Q = ggml_mul_mat(ctx, q_w, x);
    if (q_b)
        Q = ggml_add(ctx, Q, q_b);
    ggml_tensor* K = ggml_mul_mat(ctx, k_w, x);
    if (k_b)
        K = ggml_add(ctx, K, k_b);
    ggml_tensor* V = ggml_mul_mat(ctx, v_w, x);
    if (v_b)
        V = ggml_add(ctx, V, v_b);

    Q = ggml_reshape_3d(ctx, Q, hd, n_q, T);
    K = ggml_reshape_3d(ctx, K, hd, n_kv, T);
    V = ggml_reshape_3d(ctx, V, hd, n_kv, T);

    // Optional RoPE (skip for encoders with learned positional embeddings).
    if (positions) {
        Q = ggml_rope_ext(ctx, Q, positions, nullptr, hd, GGML_ROPE_TYPE_NEOX, p.n_ctx_orig, p.rope_theta, 1.0f, 0.0f,
                          1.0f, 0.0f, 0.0f);
        K = ggml_rope_ext(ctx, K, positions, nullptr, hd, GGML_ROPE_TYPE_NEOX, p.n_ctx_orig, p.rope_theta, 1.0f, 0.0f,
                          1.0f, 0.0f, 0.0f);
    }

    // GQA expansion (when n_kv_heads < n_heads).
    if (grp > 1) {
        ggml_tensor* K4 = ggml_reshape_4d(ctx, K, hd, 1, n_kv, T);
        ggml_tensor* V4 = ggml_reshape_4d(ctx, V, hd, 1, n_kv, T);
        K4 = ggml_repeat_4d(ctx, K4, hd, grp, n_kv, T);
        V4 = ggml_repeat_4d(ctx, V4, hd, grp, n_kv, T);
        K = ggml_cont(ctx, ggml_reshape_3d(ctx, K4, hd, n_q, T));
        V = ggml_cont(ctx, ggml_reshape_3d(ctx, V4, hd, n_q, T));
    }

    // Permute to flash-attention layout: (head_dim, T, n_heads).
    Q = ggml_permute(ctx, Q, 0, 2, 1, 3);
    K = ggml_permute(ctx, K, 0, 2, 1, 3);
    V = ggml_permute(ctx, V, 0, 2, 1, 3);
    // cppcheck-suppress uninitvar
    if (p.permute_cont) {
        Q = ggml_cont(ctx, Q);
        K = ggml_cont(ctx, K);
        V = ggml_cont(ctx, V);
    }

    // Flash attention (bidirectional if mask==nullptr, causal/SWA otherwise).
    ggml_tensor* attn = ggml_flash_attn_ext(ctx, Q, K, V, mask, p.attn_scale, 0.0f, 0.0f);
    attn = ggml_reshape_2d(ctx, attn, hd * n_q, T);

    // Output projection with optional bias.
    attn = ggml_mul_mat(ctx, o_w, attn);
    if (o_b)
        attn = ggml_add(ctx, attn, o_b);
    return attn;
}

// ---------------------------------------------------------------------------
// KV-cached self-attention for the LLM decoders (qwen3-asr, voxtral,
// voxtral4b, granite-speech).
//
// Replaces the Q/K/V-proj + [optional Q/K norm] + RoPE + persistent-KV-cache
// write + cache read + [manual GQA expansion] + flash-attn-ext + output-proj
// block that each of the four models has its own copy of. The helper does
// NOT do the pre-attention RMSNorm or the post-attention residual add —
// callers do those inline so the helper stays focused on the attention
// block proper (which is where the per-model knobs live).
//
// KV cache layout convention: ne = (head_dim, max_ctx, n_kv_heads, n_layers).
// Every consumer already stores its cache this way, which is why this helper
// is shareable in the first place.
// ---------------------------------------------------------------------------

// GQA expansion strategy.
//
// qwen3 and voxtral (3b) manually expand each KV head into `n_kv_grp` query
// heads via reshape_4d -> repeat_4d -> reshape_3d, and then wrap the final
// reshape in ggml_cont. voxtral4b also manually expands, but skips the final
// ggml_cont. granite skips the manual expansion entirely and relies on
// ggml_flash_attn_ext's native GQA support (pass Kfull/Vfull with n_kv heads
// directly, flash-attn handles the repeat internally).
//
// Each mode produces slightly different graph ops. Picking the wrong one
// breaks bit-identity on the regression sweep, so this is an explicit knob.
enum GqaMode {
    GQA_MANUAL_CONT = 0,   // reshape_4d / repeat_4d / reshape_3d + ggml_cont
    GQA_MANUAL_NOCONT = 1, // reshape_4d / repeat_4d / reshape_3d, no final cont
    GQA_NATIVE = 2,        // no expansion; flash_attn_ext handles GQA itself
    // No expansion on either path: flash_attn_ext handles GQA itself, and the eager path
    // relies on ggml_mul_mat broadcasting src0 over dim 2 (query head h reads KV head
    // h / n_kv_grp, the HF repeat_kv grouping). Saves a repeat + cont of the whole K/V
    // history per layer and step. Opt-in per backend, so existing graphs are unchanged.
    GQA_BROADCAST = 3,
};

struct KvSelfAttnParams {
    int n_heads;    // query heads
    int n_kv_heads; // key/value heads (== n_heads for MHA)
    int head_dim;   // per-head dimension
    int n_kv_grp;   // n_heads / n_kv_heads (caller precomputes)
    int n_ctx_orig; // RoPE n_ctx_orig (some models 0, some llm_max_pos)
    float rope_theta;
    float rope_beta_fast; // RoPE extrapolation beta_fast (qwen3/voxtral: 32, others: 0)
    float rope_beta_slow; // RoPE extrapolation beta_slow (qwen3/voxtral: 1,  others: 0)
    float attn_scale;     // usually 1/sqrt(head_dim); granite uses µP scale
    float qk_norm_eps;    // RMSNorm epsilon for optional Q/K norm (qwen3); unused otherwise
    GqaMode gqa_mode;
    int rope_type = GGML_ROPE_TYPE_NEOX; // NEOX for most models, NORMAL for fairseq2/omniasr
    // Partial-rotary RoPE: number of head-dim entries to rotate. The
    // remaining `head_dim - n_rot` entries pass through unchanged. Used
    // by Gemma4 full-attention layers (`partial_rotary_factor=0.25`,
    // i.e. n_rot = head_dim/4) and Phi-3-style models. Default 0 means
    // rotate the entire head_dim — matches every existing caller.
    int n_rot = 0;
    // Apply RMSNorm-without-learned-weight to V before the cache write.
    // Gemma4's `v_norm` is constructed with `with_scale=False`, i.e.
    // RMSNorm with no learned scale tensor — there is no weight to load,
    // we just need to run the normalisation op on V. Default false → no
    // op, matches every other consumer.
    bool v_rms_norm = false;
    // Optional per-dimension RoPE frequency factors (e.g. Llama 3 scaling).
    ggml_tensor* rope_freq_factors = nullptr;
    // Force the cached K/V to be cast to F32 before the GQA repeat/expansion,
    // exactly like the global CRISPASR_KV_READ_F32 knob but per-call. Needed on
    // Vulkan, where REPEAT has no f16→f16 pipeline (the GQA head-expansion
    // `ggml_repeat_4d` on an F16 cache aborts with "Missing op: REPEAT for f16
    // to f16"; #192). Casting to F32 first lowers it to a supported F32 REPEAT.
    // Default false → legacy F16 fast path on Metal/CPU. Caller sets it true only
    // for the Vulkan-native graph.
    bool force_kv_read_f32 = false;
    // Use explicit eager attention (mul_mat + soft_max_ext) with the QK^T scores
    // forced to GGML_PREC_F32, instead of ggml_flash_attn_ext. Slower, but the F32
    // scores are precise enough that a near-degenerate softmax doesn't flip which
    // key wins — required for MOSS-TTS-Local's 4B backbone, whose 2-way stop head
    // is sensitive to a sub-ε score error at layer ~10 (#249). This is the same
    // eager+F32 attention llama.cpp uses for LM decode. Default false →
    // flash_attn_ext perf path for every other (non-sensitive) backend. Env
    // CRISPASR_CORE_ATTN_EAGER_F32 overrides per-run for A/B testing.
    bool eager_f32_attn = false;
    // Eager path only, F16/F32 cache without a dequantising read: feed the strided per-layer cache views straight
    // to the attention mat-muls (K as is, V transposed in one copy) instead of first copying K and V into
    // contiguous tensors. Same values, two fewer copies per layer and step. Default off (opt-in per backend).
    bool eager_view_kv = false;
    // The same for the flash-attention path: hand flash_attn_ext the strided per-layer cache views instead of
    // contiguous copies. Needs GQA_NATIVE or GQA_BROADCAST (no manual repeat), so a decode step no longer copies
    // the whole K/V history of every layer. Default off; backends opt in through use_view_kv / view_kv_enabled.
    bool fa_view_kv = false;
    // Attend one query row at a time, each over exactly the keys a one-token step at its position would see, while
    // the projections and the cache write take all T rows at once. A masked block computes the same sums in another
    // order; this keeps the bits of T separate steps (as long as the mat-muls do, see core/cpu_exact_rows.h).
    // Needs no mask, no fixed_kv_len and an unquantized cache.
    bool rowwise = false;
    // YaRN: ggml includes its logarithmic magnitude correction when ext_factor
    // is nonzero. Callers must compensate a model-specific attention factor.
    float rope_freq_scale = 1.0f;
    float rope_ext_factor = 0.0f;
    float rope_attn_factor = 1.0f;
};

// Default for the decoder view-KV path (fa_view_kv + GQA_NATIVE). A backend-specific variable
// (`backend_env`, e.g. CRISPASR_VOXTRAL_VIEW_KV) wins, then CRISPASR_VIEW_KV; "0" turns it off, any
// other non-empty value on. Unset: on for CUDA, Metal and every CPU, where it was measured
// (byte-identical transcripts; voxtral 1.8x faster on a 121 s clip on an NVIDIA L4), off elsewhere.
// `gpu_default` = false leaves GPUs off as well, for backends that were only measured on a CPU.
inline bool view_kv_enabled(ggml_backend_t backend, const char* backend_env = nullptr, bool gpu_default = true) {
    for (const char* name : {backend_env, "CRISPASR_VIEW_KV"}) {
        const char* v = name ? std::getenv(name) : nullptr;
        if (v && *v)
            return std::strcmp(v, "0") != 0;
    }
    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
    if (!dev)
        return false;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char* reg_name = reg ? ggml_backend_reg_name(reg) : nullptr;
    if (reg_name && std::strcmp(reg_name, "CUDA") == 0)
        return gpu_default;
#if defined(__APPLE__)
    if (reg_name && std::strcmp(reg_name, "MTL") == 0)
        return gpu_default;
#endif
    return ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

// Switch a decoder's self-attention to the view-KV path: native GQA in flash_attn_ext, fed the strided
// cache views, instead of repeating and copying every layer's whole K/V history on each step.
inline void use_view_kv(KvSelfAttnParams& p, bool on) {
    if (on) {
        p.gqa_mode = GQA_NATIVE;
        p.fa_view_kv = true;
    }
}

// One layer's cached K or V history for flash_attn_ext: the strided view itself, or a contiguous copy. For
// decoders that build their own attention; a quantized cache is always copied.
inline ggml_tensor* kv_history(ggml_context* ctx0, ggml_tensor* layer_view, bool view_kv) {
    return view_kv && !ggml_is_quantized(layer_view->type) ? layer_view : ggml_cont(ctx0, layer_view);
}

// Attention without a mask for T queries of H heads, q: (hd, H, T), where every query gets the bits it gets alone.
// k: (hd, Tk, H), vt: (Tk, hd, H).
// Two queries in one product would go through another kernel, with sums in another order. So the queries are the
// outermost dimension, and ggml computes one product per head and query. Returns (hd*H, T).
static inline ggml_tensor* attend_rows(ggml_context* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* vt, float scale) {
    const int64_t hd = q->ne[0], H = q->ne[1], T = q->ne[2], Tk = k->ne[1];
    ggml_tensor* s = ggml_mul_mat(g, k, ggml_reshape_4d(g, q, hd, 1, H, T)); // (Tk, 1, H, T)
    ggml_prec_set_acc(s, GGML_PREC_F32);
    // ggml's softmax divides the second dimension between the threads.
    s = ggml_soft_max_ext(g, ggml_reshape_2d(g, s, Tk, H * T), nullptr, scale, 0.0f);
    ggml_tensor* o = ggml_mul_mat(g, vt, ggml_reshape_4d(g, s, Tk, 1, H, T)); // (hd, 1, H, T)
    return ggml_reshape_2d(g, o, hd * H, T);
}

// KV-cached self-attention. Writes the new K/V into the persistent cache
// slice at [n_past, n_past + T) for layer `il`, then reads the full history
// [0, n_past + T) back out and runs flash-attention against Q.
//
// Inputs:
//   x            [d_model, T]  — pre-attention normalized activations
//   q_w,k_w,v_w  projection weights (no biases for the Llama case)
//   o_w          output projection weight (no bias)
//   q_norm_w     [head_dim] Q-norm weight, or nullptr to skip (non-qwen3)
//   k_norm_w     [head_dim] K-norm weight, or nullptr to skip
//   positions    [T] I32 — absolute positions n_past, n_past+1, ...
//   causal_mask  [Lk, T] F16 or nullptr (decode path uses nullptr)
//   kv_k, kv_v   persistent cache, ne = (hd, max_ctx, n_kv, n_layers)
//   il           layer index into the cache's trailing dim
//   n_past       number of tokens already in the cache
//
// Output:
//   attn         [d_model, T] — post-output-projection tensor. Caller adds
//                                it to the residual.
// fixed_kv_len > 0: override the KV-read length (Lk) to a constant, keeping
// topology identical across calls with different n_past.  Unwritten slots are
// masked to -inf by causal_mask so they never affect output.
//
// kv_indices != nullptr: scatter the new K/V into the cache via ggml_set_rows
// keyed by the runtime indices tensor instead of the default static-offset
// ggml_cpy.  Required for graph-cache reuse across calls at different n_past:
// the static-offset path bakes n_past into the graph as a literal byte offset,
// so a cached graph built at n_past=A would write to slot A even when reused at
// n_past=B; the dynamic-index path makes the destination a runtime input. Pass
// the same `positions` tensor that's already populated with [n_past, n_past+T)
// for RoPE — the indices required for set_rows are bit-equivalent.
//
// q_b/k_b/v_b/o_b: optional projection biases. Qwen2 (mimo-asr LM) sets
// `attention_bias=true` and ships per-layer Q/K/V biases; Qwen3 / Llama /
// granite / voxtral / gemma4 do not. Default nullptr keeps the graph
// bit-identical for those callers.
//
// qkv_b: optional fused-bias for the Qwen2 fused-QKV path. When qkv_w is
// non-null and the GGUF stores a fused `attn.qkv.bias` (length q_dim +
// 2*kv_dim), pass it here — it's added to the fused matmul output before
// the Q/K/V split. q_b/k_b/v_b should be nullptr in that case (the
// caller emits one fused tensor instead of three). Algebraically
// identical to per-projection bias adds; one ggml_add op instead of
// three.
static inline ggml_tensor* kv_self_attn(ggml_context* ctx0, ggml_cgraph* gf, ggml_tensor* x, ggml_tensor* q_w,
                                        ggml_tensor* k_w, ggml_tensor* v_w, ggml_tensor* o_w, ggml_tensor* q_norm_w,
                                        ggml_tensor* k_norm_w, ggml_tensor* positions, ggml_tensor* causal_mask,
                                        ggml_tensor* kv_k, ggml_tensor* kv_v, int il, int n_past,
                                        const KvSelfAttnParams& p, ggml_tensor* qkv_w = nullptr, int fixed_kv_len = 0,
                                        ggml_tensor* kv_indices = nullptr, ggml_tensor* q_b = nullptr,
                                        ggml_tensor* k_b = nullptr, ggml_tensor* v_b = nullptr,
                                        ggml_tensor* o_b = nullptr, ggml_tensor* qkv_b = nullptr) {
    const int hd = p.head_dim;
    const int n_q = p.n_heads;
    const int n_kv = p.n_kv_heads;
    const int grp = p.n_kv_grp;
    const int T = (int)x->ne[1];
    const int Lk = fixed_kv_len > 0 ? fixed_kv_len : (n_past + T);
    // #337: the mask must be exactly Lk wide. ggml_flash_attn_ext does not check
    // it, CPU/CUDA/Metal read the mask through its own strides and so tolerate a
    // wider one, but the Vulkan FA shader derives the mask row stride from KV and
    // silently masks the wrong keys. The eager path asserts the same thing inside
    // ggml_soft_max_ext; checking here makes every backend fail at graph build.
    GGML_ASSERT(!causal_mask || causal_mask->ne[0] == Lk);

    // ---- Q/K/V projections ----
    ggml_tensor* Q;
    ggml_tensor* K;
    ggml_tensor* V;

    if (qkv_w) {
        // Fused: one matmul, then split output. The 2D views below are
        // strided (each T-row leaves gaps for the other Q/K/V), so for T>1
        // the downstream ggml_reshape_3d would fail its contiguity assert.
        // ggml_cont materialises each into its own contiguous buffer; for
        // T=1 the cont is a no-op (single row is already contiguous).
        ggml_tensor* qkv = ggml_mul_mat(ctx0, qkv_w, x);
        if (qkv_b) {
            // Fused bias (1D, length q_dim + 2*kv_dim) added before the
            // split so each Q/K/V chunk picks up its own slice. One add
            // instead of three; algebraically identical to per-proj adds.
            qkv = ggml_add(ctx0, qkv, qkv_b);
        }
        const int q_dim = n_q * hd;
        const int kv_dim = n_kv * hd;
        const size_t ts = ggml_type_size(qkv->type);
        Q = ggml_view_2d(ctx0, qkv, q_dim, T, qkv->nb[1], 0);
        K = ggml_view_2d(ctx0, qkv, kv_dim, T, qkv->nb[1], q_dim * ts);
        V = ggml_view_2d(ctx0, qkv, kv_dim, T, qkv->nb[1], (q_dim + kv_dim) * ts);
        if (T > 1) {
            Q = ggml_cont(ctx0, Q);
            K = ggml_cont(ctx0, K);
            V = ggml_cont(ctx0, V);
        }
    } else {
        Q = ggml_mul_mat(ctx0, q_w, x);
        K = ggml_mul_mat(ctx0, k_w, x);
        V = ggml_mul_mat(ctx0, v_w, x);
    }

    // Optional Q/K/V projection biases (Qwen2). Applied before reshape so
    // the bias broadcasts along the time dim; q_b/k_b/v_b are 1D.
    if (q_b)
        Q = ggml_add(ctx0, Q, q_b);
    if (k_b)
        K = ggml_add(ctx0, K, k_b);
    if (v_b)
        V = ggml_add(ctx0, V, v_b);

    Q = ggml_reshape_3d(ctx0, Q, hd, n_q, T);
    K = ggml_reshape_3d(ctx0, K, hd, n_kv, T);
    V = ggml_reshape_3d(ctx0, V, hd, n_kv, T);

    // ---- Optional Q/K RMSNorm (qwen3) ----
    if (q_norm_w) {
        Q = ggml_rms_norm(ctx0, Q, p.qk_norm_eps);
        Q = ggml_mul(ctx0, Q, q_norm_w);
    }
    if (k_norm_w) {
        K = ggml_rms_norm(ctx0, K, p.qk_norm_eps);
        K = ggml_mul(ctx0, K, k_norm_w);
    }

    // ---- Optional V RMSNorm without learned weight (gemma4) ----
    // gemma4's v_norm is `Gemma4RMSNorm(head_dim, with_scale=False)`,
    // so there is no weight tensor — we just normalise V along its
    // last (head_dim) axis, exactly as ggml_rms_norm does.
    if (p.v_rms_norm) {
        V = ggml_rms_norm(ctx0, V, p.qk_norm_eps);
    }

    // CrispASR debug hook (#249): tap the post-QK-norm, PRE-RoPE Q/K/V so the
    // moss-tts-local attention diff can split projection+qk-norm from RoPE against
    // the HF reference (q_norm / k_norm / v_proj module outputs). Same env knob as
    // the FA dump below; read-only set_output, bit-identical when the knob is unset.
    {
        const char* pre_env = std::getenv("CRISPASR_CORE_ATTN_DUMP_FA_LAYER");
        if (pre_env && (int)il == (int)std::strtol(pre_env, nullptr, 10)) {
            ggml_tensor* Qn = ggml_cont(ctx0, Q);
            ggml_set_name(Qn, "DBG_Q_prerope");
            ggml_set_output(Qn);
            ggml_build_forward_expand(gf, Qn);
            ggml_tensor* Kn = ggml_cont(ctx0, K);
            ggml_set_name(Kn, "DBG_K_prerope");
            ggml_set_output(Kn);
            ggml_build_forward_expand(gf, Kn);
            ggml_tensor* Vn = ggml_cont(ctx0, V);
            ggml_set_name(Vn, "DBG_V_new");
            ggml_set_output(Vn);
            ggml_build_forward_expand(gf, Vn);
        }
    }

    // ---- RoPE (NEOX for most models, NORMAL for fairseq2/omniasr) ----
    // p.n_rot > 0 selects partial-rotary mode (only the first n_rot
    // entries of each head are rotated; the rest pass through). 0
    // means rotate the entire head_dim, which matches every existing
    // caller's prior behaviour.
    // Skip RoPE when rope_theta <= 0 (e.g. VoxCPM2 RALM has no positional
    // encoding). powf(0, -2/d) = inf → NaN (#164).
    if (p.rope_theta > 0.0f) {
        const int n_rot = p.n_rot > 0 ? p.n_rot : hd;
        Q = ggml_rope_ext(ctx0, Q, positions, p.rope_freq_factors, n_rot, p.rope_type, p.n_ctx_orig, p.rope_theta,
                          p.rope_freq_scale, p.rope_ext_factor, p.rope_attn_factor, p.rope_beta_fast, p.rope_beta_slow);
        K = ggml_rope_ext(ctx0, K, positions, p.rope_freq_factors, n_rot, p.rope_type, p.n_ctx_orig, p.rope_theta,
                          p.rope_freq_scale, p.rope_ext_factor, p.rope_attn_factor, p.rope_beta_fast, p.rope_beta_slow);
    }

    // ---- Permute new K/V to (hd, T, n_kv) for cache write ----
    ggml_tensor* K_new_perm = ggml_permute(ctx0, K, 0, 2, 1, 3);
    ggml_tensor* V_new_perm = ggml_permute(ctx0, V, 0, 2, 1, 3);

    // ---- Write into the persistent KV cache at [n_past, n_past+T) ----
    // The default ggml_cpy(F32, slice-of-cache) path requires the
    // destination to be contiguous when the source/dst types differ
    // (CPU backend's `dup_to_q` aborts otherwise, and Metal's CPY also
    // skips non-contiguous quantised dst). For a quantised cache —
    // PLAN #60e CRISPASR_KV_QUANT={q8_0,q4_0} — we instead always use
    // `ggml_set_rows` with a per-token row-index tensor, which both
    // backends accept for F32→Q* directly. When the caller already
    // supplies `kv_indices` (cached-graph reuse path) we honour that;
    // otherwise we synthesise the indices from `positions` (which is
    // [n_past..n_past+T) by construction for RoPE — exactly the row
    // ids set_rows needs).
    const bool quant_kv = ggml_is_quantized(kv_k->type);
    // When the write goes through ggml_set_rows we keep the result tensors so
    // the read view below can be based on them (see the read path) — that gives
    // the scheduler an explicit write→read dependency edge. Without it the read
    // views the bare cache and the set_rows nodes become graph dead-ends, so on
    // Metal the KV read races the in-place set_rows write and reads stale/garbage
    // (the Lk-bucket single-step decode in orpheus/parler hits this). Mirrors
    // parler_tts's bucket read path.
    ggml_tensor* sr_k = nullptr;
    ggml_tensor* sr_v = nullptr;
    if (kv_indices || quant_kv) {
        ggml_tensor* eff_idx = kv_indices ? kv_indices : positions;
        ggml_tensor* k_layer =
            ggml_view_3d(ctx0, kv_k, hd, kv_k->ne[1], n_kv, kv_k->nb[1], kv_k->nb[2], (size_t)il * kv_k->nb[3]);
        ggml_tensor* v_layer =
            ggml_view_3d(ctx0, kv_v, hd, kv_v->ne[1], n_kv, kv_v->nb[1], kv_v->nb[2], (size_t)il * kv_v->nb[3]);
        sr_k = ggml_set_rows(ctx0, k_layer, K_new_perm, eff_idx);
        sr_v = ggml_set_rows(ctx0, v_layer, V_new_perm, eff_idx);
        ggml_build_forward_expand(gf, sr_k);
        ggml_build_forward_expand(gf, sr_v);
    } else {
        ggml_tensor* k_view = ggml_view_4d(ctx0, kv_k, hd, T, n_kv, 1, kv_k->nb[1], kv_k->nb[2], kv_k->nb[3],
                                           (size_t)il * kv_k->nb[3] + (size_t)n_past * kv_k->nb[1]);
        ggml_tensor* v_view = ggml_view_4d(ctx0, kv_v, hd, T, n_kv, 1, kv_v->nb[1], kv_v->nb[2], kv_v->nb[3],
                                           (size_t)il * kv_v->nb[3] + (size_t)n_past * kv_v->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, K_new_perm, k_view));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, V_new_perm, v_view));
    }

    // ---- Read full K/V history from cache ----
    // Cache may be allocated as F16 (default) or as a quantized type
    // (Q8_0 / Q4_0 / etc., per CRISPASR_KV_QUANT — PLAN #60e). For the
    // default F16 path the strided per-layer view becomes a contiguous
    // F16 tensor via ggml_cont (a CPY F16→F16 op). For a quantized
    // cache the equivalent CPY (Q8_0→Q8_0 etc.) isn't supported by
    // Metal, so we use ggml_cast(...,F32) which lowers to CPY Q*→F32
    // — supported on both Metal and the CPU backend (the CPU `dup`
    // dispatch only implements `Q*→F32` for the dequant-on-read path,
    // not `Q*→F16`; so F32 is the only safe target if the scheduler
    // splits the op). The cache *storage* still uses ~half the bytes
    // (for Q8_0); reads pay one dequant pass per layer per step.
    // Flash-attn-ext on Metal accepts F32 K/V natively (and F16 / quant
    // too) but mixing types across K and V isn't supported, so both
    // sides cast to the same dtype.
    // Read from the set_rows RESULT when we wrote via set_rows (sr_k/sr_v are
    // in-place views of the layer slice, so offset 0 == this layer's data);
    // otherwise read the bare cache at the per-layer offset (ggml_cpy path).
    ggml_tensor* k_read_src = sr_k ? sr_k : kv_k;
    ggml_tensor* v_read_src = sr_v ? sr_v : kv_v;
    const size_t k_read_off = sr_k ? 0 : (size_t)il * kv_k->nb[3];
    const size_t v_read_off = sr_v ? 0 : (size_t)il * kv_v->nb[3];
    // rowwise: the transposed V history (Lk, hd, n_kv) of the longest row. Every row reads its own prefix of it.
    ggml_tensor* rows_Vt = nullptr;
    // Reads the cached history and attends T query rows Q (hd, n_q, T) over Lk keys; returns (hd * n_q, T).
    auto attend = [&](ggml_tensor* Q, const int T, const int Lk) {
        ggml_tensor* k_layer_view = ggml_view_3d(ctx0, k_read_src, hd, Lk, n_kv, kv_k->nb[1], kv_k->nb[2], k_read_off);
        ggml_tensor* v_layer_view = ggml_view_3d(ctx0, v_read_src, hd, Lk, n_kv, kv_v->nb[1], kv_v->nb[2], v_read_off);
        // CRISPASR_KV_READ_F32=1 forces the cache read to dequantise (or
        // upcast F16) to F32 before flash_attn. Useful when F16 attention
        // accumulator drift on Metal sends the sampler off the rails for
        // sensitive models (chatterbox T3 — see LEARNINGS §82). Default
        // off to preserve legacy bit-exactness with the F16 fast path.
        static const bool s_kv_read_f32 = []() {
            const char* s = std::getenv("CRISPASR_KV_READ_F32");
            return s && *s && std::strcmp(s, "0") != 0;
        }();
        // Vulkan has no f16→f16 REPEAT pipeline, so the GQA head-expansion
        // (ggml_repeat_4d below) on an F16 cache aborts with "Missing op: REPEAT
        // for f16 to f16" (issue #200/#192). When the cache lives on a Vulkan
        // buffer AND we're about to take the manual-repeat path on an F16 cache,
        // force the F32 read so the repeat lowers to a supported F32 REPEAT. This
        // central detection covers every kv_self_attn caller automatically (no
        // per-backend Vulkan plumbing needed). Scoped to exactly the crash
        // condition so Metal/CPU and the GQA_NATIVE / MHA / quantized / F32-cache
        // paths stay bit-identical even on Vulkan.
        const bool gqa_manual_repeat = (p.gqa_mode != GQA_NATIVE) && (p.gqa_mode != GQA_BROADCAST) && (grp > 1);
        const bool kv_f16_repeat_on_vulkan =
            gqa_manual_repeat && (kv_k->type == GGML_TYPE_F16) && kv_k->buffer && [&]() {
                const char* bn = ggml_backend_buft_name(ggml_backend_buffer_get_type(kv_k->buffer));
                return bn && std::strstr(bn, "Vulkan") != nullptr;
            }();
        const bool want_f32_read = s_kv_read_f32 || p.force_kv_read_f32 || kv_f16_repeat_on_vulkan;
        const bool need_dequant_k = ggml_is_quantized(kv_k->type) || (want_f32_read && kv_k->type != GGML_TYPE_F32);
        const bool need_dequant_v = ggml_is_quantized(kv_v->type) || (want_f32_read && kv_v->type != GGML_TYPE_F32);
        // view_kv: see KvSelfAttnParams::eager_view_kv and fa_view_kv (no repeat, no dequant, no debug dump).
        const bool view_kv = (p.eager_f32_attn ? p.eager_view_kv : p.fa_view_kv) && !need_dequant_k &&
                             !need_dequant_v && !gqa_manual_repeat && !std::getenv("CRISPASR_CORE_ATTN_EAGER_F32") &&
                             !std::getenv("CRISPASR_CORE_ATTN_DUMP_FA_LAYER");
        ggml_tensor* Kfull = need_dequant_k ? ggml_cast(ctx0, k_layer_view, GGML_TYPE_F32)
                             : view_kv      ? k_layer_view
                                            : ggml_cont(ctx0, k_layer_view);
        ggml_tensor* Vfull = need_dequant_v ? ggml_cast(ctx0, v_layer_view, GGML_TYPE_F32)
                             : view_kv      ? v_layer_view
                                            : ggml_cont(ctx0, v_layer_view);

        // ---- GQA expansion ----
        if (gqa_manual_repeat) {
            ggml_tensor* K4 = ggml_reshape_4d(ctx0, Kfull, hd, Lk, 1, n_kv);
            ggml_tensor* V4 = ggml_reshape_4d(ctx0, Vfull, hd, Lk, 1, n_kv);
            K4 = ggml_repeat_4d(ctx0, K4, hd, Lk, grp, n_kv);
            V4 = ggml_repeat_4d(ctx0, V4, hd, Lk, grp, n_kv);
            if (p.gqa_mode == GQA_MANUAL_CONT) {
                Kfull = ggml_cont(ctx0, ggml_reshape_3d(ctx0, K4, hd, Lk, n_q));
                Vfull = ggml_cont(ctx0, ggml_reshape_3d(ctx0, V4, hd, Lk, n_q));
            } else {
                Kfull = ggml_reshape_3d(ctx0, K4, hd, Lk, n_q);
                Vfull = ggml_reshape_3d(ctx0, V4, hd, Lk, n_q);
            }
        }

        // CrispASR debug hook (#83 bisect): when CRISPASR_CORE_ATTN_DUMP_FA_LAYER
        // matches the current layer index, name + add the FA inputs and output as
        // graph outputs so chatterbox.cpp's run_t3_kv post-compute dumper can
        // fetch them. Negligible perf cost when the env knob is unset.
        auto dbg_dump_il_env = std::getenv("CRISPASR_CORE_ATTN_DUMP_FA_LAYER");
        const int dbg_dump_il = dbg_dump_il_env ? (int)std::strtol(dbg_dump_il_env, nullptr, 10) : -1;
        const bool dbg_dump = ((int)il == dbg_dump_il);
        if (dbg_dump) {
            ggml_tensor* Q_pre = ggml_cont(ctx0, Q);
            ggml_set_name(Q_pre, "DBG_Q_post_rope");
            ggml_set_output(Q_pre);
            ggml_build_forward_expand(gf, Q_pre);

            ggml_tensor* Kfull_dbg = ggml_cast(ctx0, Kfull, GGML_TYPE_F32);
            ggml_set_name(Kfull_dbg, "DBG_Kfull");
            ggml_set_output(Kfull_dbg);
            ggml_build_forward_expand(gf, Kfull_dbg);

            ggml_tensor* Vfull_dbg = ggml_cast(ctx0, Vfull, GGML_TYPE_F32);
            ggml_set_name(Vfull_dbg, "DBG_Vfull");
            ggml_set_output(Vfull_dbg);
            ggml_build_forward_expand(gf, Vfull_dbg);
        }

        // ---- Permute Q to (hd, T, n_q) for flash-attn ----
        // One query row: (hd, n_q, 1) and (hd, 1, n_q) share the layout, so view_kv reshapes instead of copying.
        Q = (view_kv && T == 1 && ggml_is_contiguous(Q)) ? ggml_reshape_3d(ctx0, Q, hd, 1, n_q)
                                                         : ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));

        // ---- Attention: flash by default, or explicit eager (CRISPASR_CORE_ATTN_EAGER_F32
        // =1). The eager path is the full-scores softmax llama.cpp uses for LM decode:
        // mul_mat QK^T -> soft_max_ext -> mul_mat V. Unlike flash_attn_ext's streaming
        // (online) softmax, it computes the whole score row before normalizing, so at a
        // near-degenerate (attention-sink) softmax it can land on a different side of a
        // sub-ε tie — the candidate mechanism for the MOSS-TTS-Local 4B layer-10
        // divergence (#249). ggml_prec_set_acc(F32) additionally forces F32 score
        // accumulation on CUDA/Metal (a no-op on CPU, which is already F32). ----
        // env overrides the per-call param: unset -> use p.eager_f32_attn; 0/1 forces.
        static const int s_eager_env = []() {
            const char* s = std::getenv("CRISPASR_CORE_ATTN_EAGER_F32");
            if (!s || !*s)
                return -1;
            return std::strcmp(s, "0") != 0 ? 1 : 0;
        }();
        const bool use_eager = (s_eager_env >= 0) ? (s_eager_env == 1) : p.eager_f32_attn;
        ggml_tensor* attn;
        if (use_eager) {
            ggml_tensor* scores = ggml_mul_mat(ctx0, Kfull, Q); // (Lk, T, n_q)
            ggml_prec_set_acc(scores, GGML_PREC_F32);
            if (view_kv && T == 1 && !causal_mask) {
                // One row per head: ggml's softmax divides the second dimension between the threads.
                scores = ggml_soft_max_ext(ctx0, ggml_reshape_2d(ctx0, scores, Lk, n_q), nullptr, p.attn_scale, 0.0f);
                scores = ggml_reshape_3d(ctx0, scores, Lk, 1, n_q);
            } else {
                scores = ggml_soft_max_ext(ctx0, scores, causal_mask, p.attn_scale, 0.0f);
            }
            ggml_tensor* Vt; // (Lk, hd, n_q)
            if (p.rowwise && x->ne[1] > 1 && view_kv) {
                if (!rows_Vt) {
                    ggml_tensor* all = ggml_view_3d(ctx0, v_read_src, hd, n_past + (int)x->ne[1], n_kv, kv_v->nb[1],
                                                    kv_v->nb[2], v_read_off);
                    rows_Vt = ggml_cont(ctx0, ggml_transpose(ctx0, all));
                }
                Vt = ggml_view_3d(ctx0, rows_Vt, Lk, hd, n_kv, rows_Vt->nb[1], rows_Vt->nb[2], 0);
            } else {
                Vt = ggml_cont(ctx0, ggml_transpose(ctx0, Vfull));
            }
            attn = ggml_mul_mat(ctx0, Vt, scores); // (hd, T, n_q) = [d, query, head]
            // Match flash_attn_ext's (hd, n_q, T) = [d, head, query] layout so the shared
            // reshape_2d(hd*n_q, T) below packs [head,query] correctly (else it scrambles
            // heads with queries — cos -0.05).
            attn = (view_kv && T == 1) ? ggml_reshape_3d(ctx0, attn, hd, n_q, 1) // same layout for one query
                                       : ggml_cont(ctx0, ggml_permute(ctx0, attn, 0, 2, 1, 3)); // (hd, n_q, T)
        } else {
            attn = ggml_flash_attn_ext(ctx0, Q, Kfull, Vfull, causal_mask, p.attn_scale, /*max_bias*/ 0.0f,
                                       /*logit_softcap*/ 0.0f);
        }
        if (dbg_dump) {
            ggml_set_name(attn, "DBG_fa_out");
            ggml_set_output(attn);
            ggml_build_forward_expand(gf, attn);
        }
        attn = ggml_reshape_2d(ctx0, attn, hd * n_q, T);
        if (dbg_dump) {
            ggml_set_name(attn, "DBG_fa_reshaped");
            ggml_set_output(attn);
            ggml_build_forward_expand(gf, attn);
        }
        return attn;
    };
    const bool rowwise = p.rowwise && T > 1;
    GGML_ASSERT(!rowwise || (!causal_mask && !kv_indices && !quant_kv && fixed_kv_len == 0));
    ggml_tensor* attn = nullptr;
    for (int i = 0; rowwise && i < T; i++) {
        ggml_tensor* qi = ggml_view_3d(ctx0, Q, hd, n_q, 1, Q->nb[1], Q->nb[2], (size_t)i * Q->nb[2]);
        ggml_tensor* ai = attend(qi, 1, n_past + i + 1);
        attn = attn ? ggml_concat(ctx0, attn, ai, 1) : ai;
    }
    if (!rowwise)
        attn = attend(Q, T, Lk);

    ggml_tensor* out = ggml_mul_mat(ctx0, o_w, attn);
    if (o_b)
        out = ggml_add(ctx0, out, o_b);
    return out;
}

} // namespace core_attn
