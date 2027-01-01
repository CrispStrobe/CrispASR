#pragma once

#include "ggml.h"

namespace core_tinyasr {

enum class AttentionKernel { materialized, fused_softmax, flash };

inline ggml_tensor* relative_softmax(ggml_context* graph, ggml_tensor* k, ggml_tensor* q, ggml_tensor* relative,
                                     bool fused) {
    auto* scores = ggml_mul_mat(graph, k, q);
    auto* bias = ggml_cont(graph, relative);
    if (fused)
        return ggml_soft_max_ext(graph, scores, bias, 1.0f, 0.0f);
    return ggml_soft_max(graph, ggml_add(graph, scores, bias));
}

} // namespace core_tinyasr
