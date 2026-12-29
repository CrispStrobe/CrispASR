// SPDX-License-Identifier: MIT
// Opt-in Granite Speech CPU policy. No other backend calls this helper.
#pragma once

#include "ggml.h"
#include <cstring>

namespace core_granite_q8 {

// Called once when building a CPU decoder graph, not in the token loop.
inline int mark_stable_q8_matmuls(ggml_cgraph* graph) {
    int marked = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto* node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_MUL_MAT || !node->src[0] || node->src[0]->type != GGML_TYPE_Q8_0)
            continue;
        ggml_mul_mat_set_hint(node, GGML_HINT_CPU_AVX512_Q8_FALLBACK);
        ++marked;
    }
    return marked;
}

inline bool enabled(const char* setting, bool cpu_only) {
    return cpu_only && setting && std::strcmp(setting, "1") == 0;
}

} // namespace core_granite_q8
