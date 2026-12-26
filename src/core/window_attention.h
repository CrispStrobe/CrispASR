#pragma once
// core/window_attention.h — causal attention over the last `context` positions, computed in blocks of queries.
//
// The MOSS audio codecs run transformers with such a window over up to 400 positions per second. Dense T x T
// attention computes the scores outside the window for nothing, and its memory grows with the square of the clip.
// A block of n queries needs n + context - 1 keys. The result is the same up to rounding.

#include "core/ggml_cpu_backend.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace core_attn {

struct WindowBlocks {
    int chunk = 2048;
    // Longer inputs get larger blocks instead of more of them, so that the graph's size has a limit.
    static constexpr int MAX_BLOCKS = 64;
    int queries(int T) const { return std::max(chunk, (T + MAX_BLOCKS - 1) / MAX_BLOCKS); }

    // Copy the keys and values of a block together before the products. A CPU reads them in place.
    bool copy = true;

    // A CPU takes small blocks. Not measured on GPUs, which get few large ones. `env` names a variable that sets the
    // size.
    static WindowBlocks for_backend(ggml_backend_t backend, const char* env = nullptr) {
        WindowBlocks b;
        if (core_cpu_backend::is_cpu(backend)) {
            b.chunk = 128;
            b.copy = false;
        }
        const char* value = env ? std::getenv(env) : nullptr;
        if (value && std::atoi(value) > 0)
            b.chunk = std::atoi(value);
        return b;
    }
};

// The mask of one stage: rows are the queries of a block, columns the keys from context - 1 before its first query.
// Allocate it as a graph input and fill it with fill_window_mask().
inline ggml_tensor* new_window_mask(ggml_context* g, int T, int context, const WindowBlocks& b) {
    const int rows = std::min(T, b.queries(T));
    return ggml_new_tensor_2d(g, GGML_TYPE_F32, rows + context - 1, rows);
}

inline void fill_window_mask(ggml_tensor* mask, int context) {
    const int64_t cols = mask->ne[0], rows = mask->ne[1];
    std::vector<float> m((size_t)(cols * rows), -INFINITY);
    for (int64_t i = 0; i < rows; i++)
        std::fill_n(m.begin() + i * cols + i, context, 0.0f);
    ggml_backend_tensor_set(mask, m.data(), 0, m.size() * sizeof(float));
}

// The part of the mask each block needs. Build it once per stage and pass it to all of its layers.
inline std::vector<ggml_tensor*> window_block_masks(ggml_context* g, ggml_tensor* mask, int T, int context,
                                                    const WindowBlocks& b) {
    const int chunk = b.queries(T);
    std::vector<ggml_tensor*> out;
    for (int q0 = 0; q0 < T; q0 += chunk) {
        const int q1 = std::min(q0 + chunk, T);
        const int before = std::min(q0, context - 1); // keys ahead of the block
        const int64_t cols = before + q1 - q0;
        const bool whole = cols == mask->ne[0] && q1 - q0 == mask->ne[1];
        out.push_back(whole ? mask
                            : ggml_cont(g, ggml_view_2d(g, mask, cols, q1 - q0, mask->nb[1],
                                                        (size_t)(context - 1 - before) * mask->nb[0])));
    }
    return out;
}

// q and k (head_dim, T, n_heads), v transposed (T, head_dim, n_heads), all contiguous. Returns (head_dim, T, n_heads).
inline ggml_tensor* window_attention(ggml_context* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                                     const std::vector<ggml_tensor*>& masks, int context, float scale,
                                     const WindowBlocks& b) {
    const int64_t hd = q->ne[0], n_heads = q->ne[2];
    const int T = (int)q->ne[1];
    auto part = [&](ggml_tensor* view) { return b.copy ? ggml_cont(g, view) : view; };
    const int chunk = b.queries(T);
    std::vector<ggml_tensor*> blocks;
    for (int q0 = 0; q0 < T; q0 += chunk) {
        const int q1 = std::min(q0 + chunk, T);
        const int k0 = std::max(0, q0 - (context - 1));
        ggml_tensor* qb = part(ggml_view_3d(g, q, hd, q1 - q0, n_heads, q->nb[1], q->nb[2], (size_t)q0 * q->nb[1]));
        ggml_tensor* kb = part(ggml_view_3d(g, k, hd, q1 - k0, n_heads, k->nb[1], k->nb[2], (size_t)k0 * k->nb[1]));
        ggml_tensor* vb = part(ggml_view_3d(g, v, q1 - k0, hd, n_heads, v->nb[1], v->nb[2], (size_t)k0 * v->nb[0]));
        ggml_tensor* scores = ggml_soft_max_ext(g, ggml_mul_mat(g, kb, qb), masks[blocks.size()], scale, 0.0f);
        blocks.push_back(ggml_mul_mat(g, vb, scores));
    }
    // Join neighbours in pairs: appending one by one would copy the first block once per block.
    while (blocks.size() > 1) {
        const size_t n = blocks.size();
        for (size_t i = 0; i + 1 < n; i += 2)
            blocks[i / 2] = ggml_concat(g, blocks[i], blocks[i + 1], 1);
        if (n % 2)
            blocks[n / 2] = blocks[n - 1];
        blocks.resize((n + 1) / 2);
    }
    return blocks[0];
}

} // namespace core_attn
