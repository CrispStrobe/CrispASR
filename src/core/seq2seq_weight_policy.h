#pragma once

#include <string_view>

namespace core_seq2seq {

// Matrices of the encoder and decoder layers ("enc.blk.N.attn_q.weight"), which only
// matrix products read. They can go into ggml's packed CPU layouts. Not the relative
// position table of T5 (attn_rel_b), which is read by row, nor the norms.
inline bool is_layer_matrix(const char* name, void*) {
    const std::string_view t(name), suffix = ".weight";
    if (t.substr(0, 8) != "enc.blk." && t.substr(0, 8) != "dec.blk.")
        return false;
    if (t.size() <= suffix.size() || t.substr(t.size() - suffix.size()) != suffix)
        return false;
    for (const std::string_view part : {"attn_q", "attn_k", "attn_v", "attn_o", "cross_q", "cross_k", "cross_v",
                                        "cross_o", "ffn_up", "ffn_down", "ffn_gate"}) {
        if (t.find(part) != std::string_view::npos)
            return true;
    }
    return false;
}

} // namespace core_seq2seq
