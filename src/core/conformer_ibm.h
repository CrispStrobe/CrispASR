// src/core/conformer_ibm.h — IBM-flavour Macaron Conformer block helpers.
//
// granite_speech.cpp and granite_nle.cpp share an identical 16-layer
// Macaron Conformer encoder (FFN1 → MHSA-with-Shaw-RPE → conv module →
// FFN2 → post-LN). The four block-internal helpers (FFN, conv module,
// fused norm + Q/KV matmul pair, Shaw block attention) and the per-layer
// Shaw RPE lookup-table builder were copy-pasted between the two TUs;
// they live here now so both runtimes share the same compiled code.
//
// Sibling of `core/fastconformer.h`, NOT a merge target — parakeet /
// canary use a different Conformer dialect (NeMo's: conv subsampling,
// MHA RPE) and forcing both into one header would muddy both. Keep them
// separate.
//
// Header-only `static inline` so the helpers inline at each call site
// and the existing numerical paths stay bit-identical (the lift is a
// pure rename).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/cpu_depthwise_conv1d.h"
#include "core/cpu_relpos_attention.h"
#include "core/ggml_cpu_backend.h"
#include "parallel_for.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

namespace core_conformer_ibm {

// Whether only matrix products read "enc.blk.N.<...>.weight", so that a CPU may keep it in one of ggml's packed layouts.
static inline bool is_matrix(const std::string& name) {
    return name.find(".ff") != std::string::npos || name.find(".attn_q.") != std::string::npos ||
           name.find(".attn_kv.") != std::string::npos || name.find(".attn_out.") != std::string::npos;
}

// The large matrices of an encoder, for core_gguf::quantize_matrices_q8().
template <typename Block> std::vector<ggml_tensor**> matrices(std::vector<Block>& blocks) {
    std::vector<ggml_tensor**> all;
    for (Block& b : blocks)
        all.insert(all.end(), {&b.ff1_up_w, &b.ff1_down_w, &b.ff2_up_w, &b.ff2_down_w, &b.attn_q_w, &b.attn_kv_w,
                               &b.attn_out_w, &b.conv_up_w, &b.conv_down_w});
    return all;
}

// A 1x1 convolution as a matrix product. The kernel is (1, in, out), or the matrix (in, out) after
// core_gguf::quantize_matrices_q8(), which a packed layout does not allow to reshape.
static inline ggml_tensor* pointwise(ggml_context* ctx0, ggml_tensor* kernel, ggml_tensor* x) {
    if (ggml_n_dims(kernel) == 3)
        kernel = ggml_reshape_2d(ctx0, kernel, kernel->ne[1], kernel->ne[2]);
    return ggml_mul_mat(ctx0, kernel, x);
}

// The depthwise convolution of the conv module, x (C, T) -> (C, T); the weights are (K, 1, C), K odd.
static inline ggml_tensor* depthwise(ggml_context* ctx0, ggml_tensor* w, ggml_tensor* x, bool cpu) {
    const int K = (int)w->ne[0], C = (int)x->ne[0], T = (int)x->ne[1];
    if (cpu && core_cpu_depthwise::supported(w))
        return core_cpu_depthwise::conv1d(ctx0, x, ggml_reshape_2d(ctx0, w, K, C), K / 2, K / 2);
    ggml_tensor* w_4d = ggml_reshape_4d(ctx0, ggml_cast(ctx0, w, GGML_TYPE_F32), K, 1, 1, C);
    ggml_tensor* x_t = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)), T, 1, C, 1);
    x_t = ggml_conv_2d_dw_direct(ctx0, w_4d, x_t, 1, 1, K / 2, 0, 1, 1);
    return ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, x_t, 1, 2, 0, 3)), C, T);
}

// FFN module (Macaron half-step): LayerNorm → up → SiLU → down. Both
// FFN1 and FFN2 use this — caller picks the per-block weights.
//
//   x   : (d, T) F32, row-major
//   out : (d, T) F32
static inline bool run_ffn(std::vector<uint8_t>& compute_meta, ggml_backend_sched_t sched, float* out, const float* x,
                           int d, int T, ggml_tensor* norm_w, ggml_tensor* norm_b, ggml_tensor* up_w, ggml_tensor* up_b,
                           ggml_tensor* down_w, ggml_tensor* down_b) {
    ggml_init_params ip = {compute_meta.size(), compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 64, false);

    ggml_tensor* inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d, T);
    ggml_set_name(inp, "ffn_in");
    ggml_set_input(inp);

    ggml_tensor* cur = ggml_norm(ctx0, inp, 1e-5f);
    if (norm_w)
        cur = ggml_mul(ctx0, cur, norm_w);
    if (norm_b)
        cur = ggml_add(ctx0, cur, norm_b);
    cur = ggml_mul_mat(ctx0, up_w, cur);
    if (up_b)
        cur = ggml_add(ctx0, cur, up_b);
    cur = ggml_silu(ctx0, cur);
    cur = ggml_mul_mat(ctx0, down_w, cur);
    if (down_b)
        cur = ggml_add(ctx0, cur, down_b);

    ggml_set_name(cur, "ffn_out");
    ggml_build_forward_expand(gf, cur);
    ggml_free(ctx0);

    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf))
        return false;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "ffn_in"), x, 0, (size_t)d * T * sizeof(float));
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS)
        return false;
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "ffn_out"), out, 0, (size_t)d * T * sizeof(float));
    return true;
}

// Fused LayerNorm + two parallel matmuls in a single graph dispatch.
// Used to apply attention norm then run Q (d → d) and KV (d → 2d) in
// one Metal/CPU round-trip. Shape contract:
//
//   x      : (d_in, T) F32
//   W_a    : (d_in, d_out_a) GGUF tensor
//   W_b    : (d_in, d_out_b) GGUF tensor
//   out_a  : (d_out_a, T) F32
//   out_b  : (d_out_b, T) F32
static inline bool run_norm_matmul_pair(std::vector<uint8_t>& compute_meta, ggml_backend_sched_t sched, float* out_a,
                                        ggml_tensor* W_a, int d_out_a, float* out_b, ggml_tensor* W_b, int d_out_b,
                                        const float* x, int d_in, int T, ggml_tensor* norm_w, ggml_tensor* norm_b,
                                        float eps) {
    ggml_init_params ip = {compute_meta.size(), compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 64, false);

    ggml_tensor* inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d_in, T);
    ggml_set_name(inp, "nmm_pair_in");
    ggml_set_input(inp);

    ggml_tensor* normed = ggml_norm(ctx0, inp, eps);
    if (norm_w)
        normed = ggml_mul(ctx0, normed, norm_w);
    if (norm_b)
        normed = ggml_add(ctx0, normed, norm_b);

    ggml_tensor* r_a = ggml_mul_mat(ctx0, W_a, normed);
    ggml_set_name(r_a, "nmm_pair_out_a");
    ggml_set_output(r_a);

    ggml_tensor* r_b = ggml_mul_mat(ctx0, W_b, normed);
    ggml_set_name(r_b, "nmm_pair_out_b");
    ggml_set_output(r_b);

    ggml_build_forward_expand(gf, r_a);
    ggml_build_forward_expand(gf, r_b);
    ggml_free(ctx0);

    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf))
        return false;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "nmm_pair_in"), x, 0, (size_t)d_in * T * sizeof(float));
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS)
        return false;
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "nmm_pair_out_a"), out_a, 0, (size_t)d_out_a * T * sizeof(float));
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "nmm_pair_out_b"), out_b, 0, (size_t)d_out_b * T * sizeof(float));
    return true;
}

// Conv module: LayerNorm → pointwise up → GLU → depthwise conv →
// folded BN → SiLU → pointwise down. BN is folded into bn_w / bn_b at
// load time so the runtime path is just multiply+add.
//
// The depthwise conv is dispatched as a (T, 1, inner, 1) batched dw
// conv with kernel K, stride 1, padding K/2.
//
//   x   : (d, T) F32
//   out : (d, T) F32
//
// Tensors are passed individually so the helper has no dependency on
// the caller's per-block struct shape (granite_enc_block vs
// granite_nle_enc_block — same fields but distinct types).
static inline bool run_conv_module(std::vector<uint8_t>& compute_meta, ggml_backend_sched_t sched, float* out,
                                   const float* x, int d, int T, ggml_tensor* norm_w, ggml_tensor* norm_b,
                                   ggml_tensor* up_w, ggml_tensor* up_b, ggml_tensor* dw_w, ggml_tensor* bn_w,
                                   ggml_tensor* bn_b, ggml_tensor* down_w, ggml_tensor* down_b) {
    ggml_init_params ip = {compute_meta.size(), compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 256, false);

    ggml_tensor* inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d, T);
    ggml_set_name(inp, "conv_in");
    ggml_set_input(inp);

    ggml_tensor* cur = ggml_norm(ctx0, inp, 1e-5f);
    if (norm_w)
        cur = ggml_mul(ctx0, cur, norm_w);
    if (norm_b)
        cur = ggml_add(ctx0, cur, norm_b);

    if (up_w) {
        cur = pointwise(ctx0, up_w, cur);
        if (up_b)
            cur = ggml_add(ctx0, cur, up_b);
    }

    int half = (int)cur->ne[0] / 2;
    ggml_tensor* x1 = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, half, T, cur->nb[1], 0));
    ggml_tensor* x2 = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, half, T, cur->nb[1], half * sizeof(float)));
    cur = ggml_mul(ctx0, x1, ggml_sigmoid(ctx0, x2));

    if (dw_w)
        cur = depthwise(ctx0, dw_w, cur, false);

    if (bn_w && bn_b) {
        cur = ggml_mul(ctx0, cur, bn_w);
        cur = ggml_add(ctx0, cur, bn_b);
    }
    cur = ggml_silu(ctx0, cur);

    if (down_w) {
        cur = pointwise(ctx0, down_w, cur);
        if (down_b)
            cur = ggml_add(ctx0, cur, down_b);
    }

    ggml_set_name(cur, "conv_out");
    ggml_build_forward_expand(gf, cur);
    ggml_free(ctx0);

    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf))
        return false;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "conv_in"), x, 0, (size_t)d * T * sizeof(float));
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS)
        return false;
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "conv_out"), out, 0, (size_t)d * T * sizeof(float));
    return true;
}

// Block-local Shaw RPE attention on CPU.
//
//   For each block of ctx_size frames and each head:
//     attn[c,r] = (Q[c]·K[r] + Q[c]·RPE[c,r]) * scale,  softmax along r,
//     out[c]    = sum_r softmax * V[r]
//
// Check if sequential baseline conformer attention is requested.
static inline bool crispasr_conformer_serial() {
    const char* e = std::getenv("CRISPASR_CONFORMER_SERIAL");
    return (e && *e && std::strcmp(e, "0") != 0);
}

static inline void shaw_block_attention_cpu_baseline(float* out, const float* Q_data, const float* K_data,
                                                     const float* V_data, const float* rpe, int T, int n_heads, int hd,
                                                     int ctx_size, float scale, int remainder, int n_threads = 0) {
    const int d = n_heads * hd;
    const int n_blocks = (T + ctx_size - 1) / ctx_size;

#if defined(_OPENMP)
    const int nt = core_parallel::resolve_threads_for_work(
        n_blocks * n_heads, n_threads, (uint64_t)std::min(T, ctx_size) * std::min(T, ctx_size) * hd, 65536);
#pragma omp parallel for collapse(2) schedule(static) num_threads(nt) if (nt > 1)
#else
    (void)n_threads;
#endif
    for (int blk = 0; blk < n_blocks; blk++) {
        for (int h = 0; h < n_heads; h++) {
            const int blk_start = blk * ctx_size;
            const int blk_len = (blk == n_blocks - 1 && remainder > 0) ? remainder : ctx_size;
            std::vector<float> scores((size_t)ctx_size * ctx_size);

            for (int c = 0; c < blk_len; c++) {
                for (int r = 0; r < blk_len; r++) {
                    float qk = 0.0f;
                    float pos = 0.0f;
                    for (int dd = 0; dd < hd; dd++) {
                        int q_idx = (h * hd + dd) + (blk_start + c) * d;
                        int k_idx = (h * hd + dd) + (blk_start + r) * d;
                        float q_val = Q_data[q_idx];
                        float k_val = K_data[k_idx];
                        qk += q_val * k_val;
                        if (rpe)
                            pos += q_val * rpe[(size_t)(c * ctx_size + r) * hd + dd];
                    }
                    scores[c * blk_len + r] = (qk + pos) * scale;
                }
            }

            for (int c = 0; c < blk_len; c++) {
                float max_val = -1e30f;
                for (int r = 0; r < blk_len; r++)
                    if (scores[c * blk_len + r] > max_val)
                        max_val = scores[c * blk_len + r];
                float sum = 0.0f;
                for (int r = 0; r < blk_len; r++) {
                    scores[c * blk_len + r] = std::exp(scores[c * blk_len + r] - max_val);
                    sum += scores[c * blk_len + r];
                }
                float inv_sum = 1.0f / (sum + 1e-10f);
                for (int r = 0; r < blk_len; r++)
                    scores[c * blk_len + r] *= inv_sum;
            }

            for (int c = 0; c < blk_len; c++) {
                for (int dd = 0; dd < hd; dd++) {
                    float sum = 0.0f;
                    for (int r = 0; r < blk_len; r++) {
                        int v_idx = (h * hd + dd) + (blk_start + r) * d;
                        sum += scores[c * blk_len + r] * V_data[v_idx];
                    }
                    out[(h * hd + dd) + (blk_start + c) * d] = sum;
                }
            }
        }
    }
}

static inline void shaw_block_attention_cpu_accelerated(float* out, const float* Q_data, const float* K_data,
                                                        const float* V_data, const float* rpe, int T, int n_heads,
                                                        int hd, int ctx_size, float scale, int remainder,
                                                        int n_threads = 0) {
    const int d = n_heads * hd;
    const int n_blocks = (T + ctx_size - 1) / ctx_size;
    const int total_items = n_blocks * n_heads;
    const uint64_t work_per_item = (uint64_t)std::min(T, ctx_size) * std::min(T, ctx_size) * hd;
#if defined(_OPENMP)
    constexpr uint64_t grain = 65536;
#else
    constexpr uint64_t grain = 262144;
#endif
    core_parallel::for_each_chunk_work(total_items, n_threads, work_per_item, grain, [&](int begin_idx, int end_idx) {
        std::vector<float> scores((size_t)ctx_size * ctx_size);
        for (int idx = begin_idx; idx < end_idx; idx++) {
            const int blk = idx / n_heads;
            const int h = idx % n_heads;
            const int blk_start = blk * ctx_size;
            const int blk_len = (blk == n_blocks - 1 && remainder > 0) ? remainder : ctx_size;

            for (int c = 0; c < blk_len; c++) {
                const float* q = Q_data + (blk_start + c) * d + h * hd;
                for (int r = 0; r < blk_len; r++) {
                    const float* k = K_data + (blk_start + r) * d + h * hd;
                    const float* p = rpe ? (rpe + ((size_t)(c * ctx_size + r) * hd)) : nullptr;
                    float qk = 0.0f;
                    float pos = 0.0f;
                    for (int dd = 0; dd < hd; dd++) {
                        float q_val = q[dd];
                        qk += q_val * k[dd];
                        if (p)
                            pos += q_val * p[dd];
                    }
                    scores[c * blk_len + r] = (qk + pos) * scale;
                }
            }

            for (int c = 0; c < blk_len; c++) {
                float max_val = -1e30f;
                for (int r = 0; r < blk_len; r++) {
                    if (scores[c * blk_len + r] > max_val)
                        max_val = scores[c * blk_len + r];
                }
                float sum = 0.0f;
                for (int r = 0; r < blk_len; r++) {
                    scores[c * blk_len + r] = std::exp(scores[c * blk_len + r] - max_val);
                    sum += scores[c * blk_len + r];
                }
                float inv_sum = 1.0f / (sum + 1e-10f);
                for (int r = 0; r < blk_len; r++)
                    scores[c * blk_len + r] *= inv_sum;
            }

            for (int c = 0; c < blk_len; c++) {
                float* out_row = out + (blk_start + c) * d + h * hd;
                std::fill_n(out_row, hd, 0.0f);
                for (int r = 0; r < blk_len; r++) {
                    const float s = scores[c * blk_len + r];
                    const float* v_row = V_data + (blk_start + r) * d + h * hd;
                    for (int dd = 0; dd < hd; dd++) {
                        out_row[dd] += s * v_row[dd];
                    }
                }
            }
        }
    });
}

// The last block may have `remainder` valid frames; positions beyond it
// are computed but their values are unused by the caller (residuals
// write out of bounds against zeroed tail data).
//
//   Q / K / V : (n_heads * hd, T) row-major
//   rpe       : (ctx_size, ctx_size, hd) precomputed lookup, or nullptr
//               (granite-nle's per-layer table may be empty if the
//               layer's attn_rel_pos_w had an unsupported quant type)
static inline void shaw_block_attention_cpu(float* out, const float* Q_data, const float* K_data, const float* V_data,
                                            const float* rpe, int T, int n_heads, int hd, int ctx_size, float scale,
                                            int remainder, int n_threads = 0) {
    if (crispasr_conformer_serial()) {
        shaw_block_attention_cpu_baseline(out, Q_data, K_data, V_data, rpe, T, n_heads, hd, ctx_size, scale, remainder,
                                          1);
    } else {
        shaw_block_attention_cpu_accelerated(out, Q_data, K_data, V_data, rpe, T, n_heads, hd, ctx_size, scale,
                                             remainder, n_threads);
    }
}

// The rows of Shaw's position embeddings (2 * max_pos + 1, hd) that blocks of ctx_size frames use, one per distance:
//
//   out[p * hd + e] = emb[ctx_size - 1 - p + max_pos][e]     p = 0 .. 2 * ctx_size - 2
//
// so the row for query c and key r is ctx_size - 1 - (c - r). `rpe_w` may be quantized. Returns false if its type cannot
// be converted; the caller then skips the layer or runs without positions.
static inline bool shaw_positions(ggml_tensor* rpe_w, int ctx_size, int hd, int max_pos, std::vector<float>& out) {
    if (!rpe_w || ctx_size < 1)
        return false;
    const int emb_size = 2 * max_pos + 1;
    std::vector<float> emb((size_t)emb_size * hd);
    if (rpe_w->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(rpe_w, emb.data(), 0, emb.size() * sizeof(float));
    } else {
        std::vector<uint8_t> raw(ggml_nbytes(rpe_w));
        ggml_backend_tensor_get(rpe_w, raw.data(), 0, raw.size());
        const struct ggml_type_traits* tt = ggml_get_type_traits(rpe_w->type);
        if (!tt || !tt->to_float)
            return false;
        tt->to_float(raw.data(), emb.data(), (int64_t)emb.size());
    }
    const int rows = 2 * ctx_size - 1;
    out.resize((size_t)rows * hd);
    for (int p = 0; p < rows; p++) {
        const int row = std::min(std::max(ctx_size - 1 - p + max_pos, 0), emb_size - 1);
        std::memcpy(out.data() + (size_t)p * hd, emb.data() + (size_t)row * hd, (size_t)hd * sizeof(float));
    }
    return true;
}

// The same rows for every pair of frames, as the graphs for GPUs and shaw_block_attention_cpu() want them:
// out[(c * ctx_size + r) * hd + e] for query c and key r. 200 frames of 128 values are 20 MB.
static inline void expand_shaw_positions(const std::vector<float>& positions, int ctx_size, int hd,
                                         std::vector<float>& out) {
    out.resize((size_t)ctx_size * ctx_size * hd);
    // query c, keys 0 .. ctx_size - 1: consecutive rows
    for (int c = 0; c < ctx_size; c++)
        std::memcpy(out.data() + (size_t)c * ctx_size * hd, positions.data() + (size_t)(ctx_size - 1 - c) * hd,
                    (size_t)ctx_size * hd * sizeof(float));
}

// Fills the inputs of an encoder graph with the positions of all layers, whichever it has: "rpe_positions" [hd, 2 *
// ctx_size - 1, layers] or "rpe_lookup" [ctx_size * hd, ctx_size, layers].
static inline void set_shaw_inputs(ggml_cgraph* gf, const std::vector<std::vector<float>>& positions, int ctx_size,
                                   int hd) {
    std::vector<float> pairs;
    if (ggml_tensor* t = ggml_graph_get_tensor(gf, "rpe_positions"))
        for (size_t il = 0; il < positions.size(); il++)
            ggml_backend_tensor_set(t, positions[il].data(), il * t->nb[2], positions[il].size() * sizeof(float));
    if (ggml_tensor* t = ggml_graph_get_tensor(gf, "rpe_lookup"))
        for (size_t il = 0; il < positions.size(); il++) {
            expand_shaw_positions(positions[il], ctx_size, hd, pairs);
            ggml_backend_tensor_set(t, pairs.data(), il * t->nb[2], pairs.size() * sizeof(float));
        }
}

// In graphs that run on the CPU: the attention and the depthwise convolution as one operation each.
// CRISPASR_GRANITE_CPU_OPS=0 keeps the graph the GPU backends use.
static inline bool cpu_ops(ggml_backend_t backend) {
    static const bool on = [] {
        const char* e = std::getenv("CRISPASR_GRANITE_CPU_OPS");
        return !(e && *e == '0') && core_cpu_relpos::available();
    }();
    return on && backend && core_cpu_backend::is_cpu(backend);
}

// Block attention with Shaw's positions on the CPU. Q (d, T) and KV (2d, T), keys first, straight from the matrix
// products; positions [hd, 2 * ctx_size - 1] of this layer -> (d, T)
static inline ggml_tensor* shaw_attention(ggml_context* ctx0, ggml_tensor* Q, ggml_tensor* KV, ggml_tensor* positions,
                                          int hd, int ctx_size) {
    const int64_t d = Q->ne[0], T = Q->ne[1];
    ggml_tensor* K = ggml_view_3d(ctx0, KV, hd, d / hd, T, hd * sizeof(float), KV->nb[1], 0);
    ggml_tensor* V = ggml_view_3d(ctx0, KV, hd, d / hd, T, hd * sizeof(float), KV->nb[1], d * sizeof(float));
    return core_cpu_relpos::block_attention(ctx0, Q, K, V, positions, ctx_size);
}

} // namespace core_conformer_ibm
