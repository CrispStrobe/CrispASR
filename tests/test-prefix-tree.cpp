// test-prefix-tree.cpp: core/prefix_tree.h
#include "core/prefix_tree.h"

#include <cstdio>

int main() {
    const std::vector<std::vector<int32_t>> texts = {{7, 1, 2, 3}, {7, 1, 5, 3}, {7, 1, 2}, {7, 7, 7}, {7, 1, 2, 3, 3}};
    core_beam_tree::prefix_tree tree;
    std::vector<std::vector<int32_t>> nodes;
    for (const auto& text : texts) {
        nodes.emplace_back();
        int32_t node = -1;
        for (int32_t t : text)
            nodes.back().push_back(node = tree.add(node, t));
    }
    // 7 | 1 | 2 | 3 | 5 | 3 | 7 | 7 | 3
    bool ok = tree.token == std::vector<int32_t>({7, 1, 2, 3, 5, 3, 7, 7, 3}) && nodes[2].back() == nodes[0][2] &&
              nodes[1].back() != nodes[0].back() && nodes[4][3] == nodes[0][3];
    const std::vector<float> mask = tree.attention_mask();
    const size_t n = tree.token.size();
    for (size_t i = 0; i < texts.size(); i++)
        for (size_t j = 0; j < texts[i].size(); j++) {
            const size_t q = (size_t)nodes[i][j];
            ok &= tree.token[q] == texts[i][j] && tree.position[q] == (int32_t)j;
            size_t seen = 0;
            for (size_t k = 0; k < n; k++)
                seen += mask[q * n + k] == 0.0f;
            ok &= seen == j + 1; // the text up to here and nothing else
            for (size_t k = 0; k <= j; k++)
                ok &= mask[q * n + (size_t)nodes[i][k]] == 0.0f;
        }
    printf("%s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
