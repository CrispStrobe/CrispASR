#pragma once

#include "ggml.h"

#include <cmath>

namespace core_firered {

// K and V are [model width, time], with all heads interleaved per frame.
// A single query attends to exactly the supplied frames.
inline ggml_tensor* decoder_attention(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, int heads) {
    const int64_t head_dim = q->ne[0] / heads;
    auto per_head = [&](ggml_tensor* x) {
        return ggml_permute(ctx, ggml_reshape_3d(ctx, x, head_dim, heads, x->ne[1]), 0, 2, 1, 3);
    };
    auto* scores = ggml_mul_mat(ctx, per_head(k), per_head(q));
    scores = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / std::sqrt((float)head_dim), 0.0f);
    auto* values = ggml_cont(ctx, ggml_transpose(ctx, per_head(v)));
    return ggml_reshape_1d(ctx, ggml_mul_mat(ctx, values, scores), q->ne[0]);
}

} // namespace core_firered
