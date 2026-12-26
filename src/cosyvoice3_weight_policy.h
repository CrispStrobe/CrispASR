#pragma once

#include <string_view>

namespace cosyvoice3_weights {

// Matrices of the speech LLM ("blk.N.*.weight") and of the flow's DiT blocks
// ("cosyvoice3.flow.dit.blk.N.*.w"), which are read by matrix products only. They can
// go into ggml's packed CPU layouts. Everything else stays plain: embeddings are
// read by row, convolution kernels by im2col.
inline bool is_block_matrix(const char* name, void*) {
    const std::string_view tensor(name);
    const auto is = [tensor](std::string_view prefix, std::string_view suffix) {
        return tensor.size() > prefix.size() + suffix.size() && tensor.substr(0, prefix.size()) == prefix &&
               tensor.substr(tensor.size() - suffix.size()) == suffix;
    };
    return (is("blk.", ".weight") || is("cosyvoice3.flow.dit.blk.", ".w")) &&
           tensor.find("norm") == std::string_view::npos;
}

} // namespace cosyvoice3_weights
