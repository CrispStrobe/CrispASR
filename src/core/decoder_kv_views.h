#pragma once
// core/decoder_kv_views.h — self-attention (and, if any, cross-attention) caches of a transformer decoder, kept on the
// compute backend and read in place, for decoders that build their own softmax attention.
//
// Such decoders (Dia, Parler, SpeechT5, ArkTTS) kept their K/V history in host memory and rebuilt, uploaded and
// transposed all of it on every step. Here a step writes one position and attends over views. The two matrix
// products keep the shapes of the host path, so the results are equal bit for bit.

#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <vector>

namespace core_attn {

// Per layer; B sequences, one block of positions per head. Values are stored transposed, as the attention
// product reads them.
struct DecoderKvViews {
    std::vector<ggml_tensor*> self_k;  // (head_dim, max_steps, n_kv_heads, B)
    std::vector<ggml_tensor*> self_v;  // (max_steps, head_dim, n_kv_heads, B)
    std::vector<ggml_tensor*> cross_k; // (head_dim, T_enc, n_heads, B)
    std::vector<ggml_tensor*> cross_v; // (T_enc, head_dim, n_heads, B)
    std::vector<ggml_tensor*> writes;  // cache writes of the step being built, in layer order
    float scale = 1.0f;                // of the attention scores; 1 adds no scaling node
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    DecoderKvViews() = default;
    DecoderKvViews(const DecoderKvViews&) = delete;
    DecoderKvViews& operator=(const DecoderKvViews&) = delete;
    ~DecoderKvViews() { reset(); }

    // Call before freeing the backend.
    void reset() {
        if (buf)
            ggml_backend_buffer_free(buf);
        if (ctx)
            ggml_free(ctx);
        buf = nullptr;
        ctx = nullptr;
        for (auto* v : {&self_k, &self_v, &cross_k, &cross_v, &writes})
            v->clear();
    }

    // T_enc = 0: no cross-attention.
    bool init(ggml_backend_t backend, int n_layers, int head_dim, int n_heads, int n_kv_heads, int max_steps, int T_enc,
              ggml_type cross_type, int B, float score_scale) {
        reset();
        scale = score_scale;
        ctx = ggml_init({(size_t)(4 * n_layers) * ggml_tensor_overhead(), nullptr, true});
        if (!ctx)
            return false;
        for (int l = 0; l < n_layers; l++) {
            self_k.push_back(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, max_steps, n_kv_heads, B));
            self_v.push_back(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, max_steps, head_dim, n_kv_heads, B));
            if (T_enc <= 0)
                continue;
            cross_k.push_back(ggml_new_tensor_4d(ctx, cross_type, head_dim, T_enc, n_heads, B));
            cross_v.push_back(ggml_new_tensor_4d(ctx, cross_type, T_enc, head_dim, n_heads, B));
        }
        // Not cleared: a step only reads positions already written.
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf)
            reset();
        return buf != nullptr;
    }

    // Fills positions 0..T-1 of one layer's cache from host memory laid out (head_dim, heads, T, B), in the
    // cache's own type.
    template <typename T>
    static void fill(ggml_tensor* k, ggml_tensor* v, const T* k_src, const T* v_src, int64_t n_pos) {
        const int64_t hd = k->ne[0], heads = k->ne[2], B = k->ne[3];
        GGML_ASSERT(ggml_type_size(k->type) == sizeof(T) && n_pos <= k->ne[1]);
        std::vector<T> k_dst((size_t)(n_pos * hd)), v_dst((size_t)(n_pos * hd));
        for (int64_t b = 0; b < B; b++)
            for (int64_t h = 0; h < heads; h++) {
                for (int64_t t = 0; t < n_pos; t++)
                    for (int64_t i = 0; i < hd; i++) {
                        const int64_t src = ((b * n_pos + t) * heads + h) * hd + i;
                        k_dst[t * hd + i] = k_src[src];
                        v_dst[i * n_pos + t] = v_src[src];
                    }
                ggml_backend_tensor_set(k, k_dst.data(), b * k->nb[3] + h * k->nb[2], k_dst.size() * sizeof(T));
                const size_t v_off = b * v->nb[3] + h * v->nb[2];
                if (n_pos == v->ne[0])
                    ggml_backend_tensor_set(v, v_dst.data(), v_off, v_dst.size() * sizeof(T));
                else
                    for (int64_t i = 0; i < hd; i++)
                        ggml_backend_tensor_set(v, &v_dst[i * n_pos], v_off + i * v->nb[1], n_pos * sizeof(T));
            }
    }
    template <typename T> void set_cross(int l, const T* k_src, const T* v_src) {
        fill(cross_k[l], cross_v[l], k_src, v_src, cross_k[l]->ne[1]);
    }
    void set_self(int l, const float* k_src, const float* v_src, int n_pos) {
        fill(self_k[l], self_v[l], k_src, v_src, n_pos);
    }

    // One query position q (head_dim, n_heads, 1, B) against K (head_dim, T, heads, B) and transposed V. With fewer
    // K/V heads than query heads, ggml_mul_mat lets each serve n_heads / heads consecutive ones, so nothing is
    // repeated. `bias` (T) is added to the scores of every head; `weights` receives the softmax
    // (T, 1, n_heads, B). Returns (head_dim * n_heads, 1, B).
    ggml_tensor* attend(ggml_context* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v_t, ggml_tensor* bias = nullptr,
                        ggml_tensor** weights = nullptr) const {
        const int64_t hd = q->ne[0], n_heads = q->ne[1], B = q->ne[3];
        GGML_ASSERT(q->ne[2] == 1);
        ggml_tensor* kq = ggml_mul_mat(g, k, ggml_reshape_4d(g, q, hd, 1, n_heads, B));
        if (scale != 1.0f)
            kq = ggml_scale(g, kq, scale);
        if (bias)
            kq = ggml_add(g, kq, bias);
        ggml_tensor* w = ggml_soft_max(g, kq);
        if (weights)
            *weights = w;
        ggml_tensor* out = ggml_mul_mat(g, v_t, w);
        return ggml_reshape_3d(g, out, hd * n_heads, 1, B);
    }

    // Stores k and v, both contiguous (head_dim, n_kv_heads, 1, B) in any shape, at `pos`, then attends over
    // positions 0..pos.
    ggml_tensor* self_attend(ggml_context* g, int l, int pos, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v) {
        ggml_tensor *ck = self_k[l], *cv = self_v[l];
        const int64_t hd = ck->ne[0], n_kv = ck->ne[2], B = ck->ne[3];
        writes.push_back(
            ggml_cpy(g, ggml_reshape_4d(g, k, hd, 1, n_kv, B),
                     ggml_view_4d(g, ck, hd, 1, n_kv, B, ck->nb[1], ck->nb[2], ck->nb[3], (size_t)pos * ck->nb[1])));
        writes.push_back(
            ggml_cpy(g, ggml_reshape_4d(g, v, 1, hd, n_kv, B),
                     ggml_view_4d(g, cv, 1, hd, n_kv, B, cv->nb[1], cv->nb[2], cv->nb[3], (size_t)pos * cv->nb[0])));
        return attend(g, q, ggml_view_4d(g, ck, hd, pos + 1, n_kv, B, ck->nb[1], ck->nb[2], ck->nb[3], 0),
                      ggml_view_4d(g, cv, pos + 1, hd, n_kv, B, cv->nb[1], cv->nb[2], cv->nb[3], 0));
    }

    ggml_tensor* cross_attend(ggml_context* g, int l, ggml_tensor* q, ggml_tensor* bias = nullptr,
                              ggml_tensor** weights = nullptr) const {
        return attend(g, q, cross_k[l], cross_v[l], bias, weights);
    }

    // Call before adding the step's outputs to the graph: in layer order, every write lands ahead of its reads.
    void expand_writes(ggml_cgraph* gf) {
        for (ggml_tensor* w : writes)
            ggml_build_forward_expand(gf, w);
        writes.clear();
    }
};

} // namespace core_attn
