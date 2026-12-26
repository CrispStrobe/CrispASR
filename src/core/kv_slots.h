// kv_slots.h - beam search with one slot of the self-attention cache per beam, all beams in one graph.
//
// The cache has the shape (head_dim, positions, heads, layers * slots); layer il, slot b is at il * slots + b, so the
// slots of a layer lie next to each other and one view of ne3 = beams covers them.
#pragma once

#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace core_kv_slots {

// Slot i continues what slot src[i] holds, for the first n_past positions. The cache must be in CPU memory.
inline void reorder(ggml_tensor* kv, int slots, const std::vector<int>& src, int n_past, std::vector<uint8_t>& tmp) {
    const int n = (int)src.size();
    const size_t row = kv->nb[1] * (size_t)n_past; // what one head holds
    std::vector<char> keep((size_t)n, 0);          // slots that another beam continues: saved before they change
    for (int i = 0; i < n; i++)
        if (src[(size_t)i] != i)
            keep[(size_t)src[(size_t)i]] = 1;
    tmp.resize((size_t)n * row);
    const int64_t layers = kv->ne[3] / slots;
    for (int64_t il = 0; il < layers; il++) {
        for (int64_t h = 0; h < kv->ne[2]; h++) {
            uint8_t* base = (uint8_t*)kv->data + (size_t)(il * slots) * kv->nb[3] + (size_t)h * kv->nb[2];
            for (int b = 0; b < n; b++)
                if (keep[(size_t)b])
                    std::memcpy(tmp.data() + (size_t)b * row, base + (size_t)b * kv->nb[3], row);
            for (int i = 0; i < n; i++)
                if (src[(size_t)i] != i)
                    std::memcpy(base + (size_t)i * kv->nb[3], tmp.data() + (size_t)src[(size_t)i] * row, row);
        }
    }
}

} // namespace core_kv_slots
