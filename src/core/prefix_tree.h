// core/prefix_tree.h: score many candidate texts with an attention decoder in one pass.
//
// The candidates of a beam search differ in a few words. Decoded one by one, their common beginnings are computed again
// for each. As a tree every different beginning is one token of a single sequence: it has the position it has in its
// text, and the attention mask lets it see only the tokens before it in that text.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace core_beam_tree {

// Token sequences that share their beginnings: every node is a prefix, its last token and the node before it (-1: none).
struct prefix_tree {
    std::vector<int32_t> token, position, before;
    std::map<std::pair<int32_t, int32_t>, int32_t> child; // (node, token) -> node

    int32_t add(int32_t node, int32_t tok) {
        const auto found = child.emplace(std::make_pair(node, tok), (int32_t)token.size());
        if (found.second) {
            token.push_back(tok);
            position.push_back(node < 0 ? 0 : position[(size_t)node] + 1);
            before.push_back(node);
        }
        return found.first->second;
    }

    // (keys, queries), to be added to the attention scores: a token sees itself and the tokens before it.
    std::vector<float> attention_mask() const {
        const size_t n = token.size();
        std::vector<float> mask(n * n, -INFINITY);
        for (size_t q = 0; q < n; q++)
            for (int32_t k = (int32_t)q; k >= 0; k = before[(size_t)k])
                mask[q * n + (size_t)k] = 0.0f;
        return mask;
    }
};

} // namespace core_beam_tree
