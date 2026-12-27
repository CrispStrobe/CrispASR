// core/windowed_attention.h: causal attention to the last `window` frames, as one ggml_flash_attn_ext() over blocks.
//
// With one mask of all frames times all frames, nearly all scores of a long input are computed and thrown away, and
// the mask alone needs 2 T^2 bytes. Here a block of at most `window` queries has as keys itself and the window - 1
// frames before it. The blocks are the batch dimension of the attention.
//
// Tested on the CPU backend. Up to `window` frames it is the ordinary causal attention.

#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace core_windowed_attention {

// The mask for T frames, a graph input: (keys of a block, its queries, 1, blocks). Fill it with set_mask().
inline ggml_tensor* new_mask(ggml_context* ctx, int64_t T, int64_t window) {
    GGML_ASSERT(T > 0 && window > 0);
    const int64_t count = (T + window - 1) / window, block = (T + count - 1) / count;
    const int64_t before = count > 1 ? window - 1 : 0;
    ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, before + block, block, 1, count);
    ggml_set_name(mask, "windowed_mask");
    ggml_set_input(mask);
    return mask;
}

inline void set_mask(ggml_tensor* mask, int64_t window) {
    const int64_t keys = mask->ne[0], block = mask->ne[1], before = keys - block;
    std::vector<ggml_fp16_t> data((size_t)ggml_nelements(mask), ggml_fp32_to_fp16(-INFINITY));
    for (int64_t b = 0; b < mask->ne[3]; b++) {
        for (int64_t query = 0; query < block; query++) {
            const int64_t last = before + query; // its own column
            const int64_t first = std::max({last - window + 1, before - b * block, (int64_t)0});
            ggml_fp16_t* row = data.data() + (b * block + query) * keys;
            std::fill(row + first, row + last + 1, ggml_fp32_to_fp16(0.0f));
        }
    }
    ggml_backend_tensor_set(mask, data.data(), 0, ggml_nbytes(mask));
}

// q, k, v: (head size, T, heads), contiguous; the mask of the same T. Returns (head size * heads, T).
inline ggml_tensor* attention(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask,
                              float scale) {
    const int64_t T = q->ne[1], heads = q->ne[2], keys = mask->ne[0], block = mask->ne[1], count = mask->ne[3];
    const int before = (int)(keys - block), after = (int)(block * count - T); // zeros, hidden by the mask
    auto split = [&](ggml_tensor* t, int front, int64_t frames) {
        if (front + after > 0)
            t = ggml_pad_ext(ctx, t, 0, 0, front, after, 0, 0, 0, 0);
        return ggml_view_4d(ctx, t, t->ne[0], frames, heads, count, t->nb[1], t->nb[2], block * t->nb[1], 0);
    };
    ggml_tensor* y = ggml_flash_attn_ext(ctx, split(q, 0, block), split(k, before, keys), split(v, before, keys), mask,
                                         scale, 0.0f, 0.0f); // (head size, heads, block, count)
    return ggml_view_2d(ctx, ggml_reshape_2d(ctx, y, v->ne[0] * heads, block * count), v->ne[0] * heads, T, y->nb[2],
                        0);
}

} // namespace core_windowed_attention
