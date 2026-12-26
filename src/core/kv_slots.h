// kv_slots.h - the self-attention cache in beam search: a slot per beam for all beams in one graph, or a copy of every
// word for beams that take turns in one cache.
//
// With slots, the cache has the shape (head_dim, positions, heads, layers * slots); layer il, slot b is at il * slots + b, so the
// slots of a layer lie next to each other and one view of ne3 = beams covers them.
#pragma once

#include "core/beam_decode.h"
#include "ggml-backend.h"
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

// Lets core_beam_decode::run_with_probs copy the words of a beam back into the cache instead of decoding them again.
// `kv` are all its tensors, of the shape (head_dim, positions, heads[, layers]). Does nothing on a GPU's memory.
inline void keep_words(core_beam_decode::Config& cfg, const std::vector<ggml_tensor*>& kv) {
    size_t bytes = 0;
    for (const ggml_tensor* t : kv) {
        if (!t || !t->data || !t->buffer || !ggml_backend_buffer_is_host(t->buffer))
            return;
        bytes += ggml_row_size(t->type, t->ne[0]) * (size_t)(t->ne[2] * t->ne[3]);
    }
    const auto each_row = [kv](int pos, auto&& copy) {
        for (const ggml_tensor* t : kv) {
            const size_t row = ggml_row_size(t->type, t->ne[0]);
            for (int64_t l = 0; l < t->ne[3]; l++)
                for (int64_t h = 0; h < t->ne[2]; h++)
                    copy((uint8_t*)t->data + (size_t)l * t->nb[3] + (size_t)h * t->nb[2] + (size_t)pos * t->nb[1], row);
        }
    };
    cfg.save_word = [each_row, bytes](int pos, std::vector<uint8_t>& out) {
        out.resize(bytes);
        uint8_t* p = out.data();
        each_row(pos, [&p](const uint8_t* row, size_t n) {
            std::memcpy(p, row, n);
            p += n;
        });
    };
    cfg.load_word = [each_row](int pos, const std::vector<uint8_t>& in) {
        const uint8_t* p = in.data();
        each_row(pos, [&p](uint8_t* row, size_t n) {
            std::memcpy(row, p, n);
            p += n;
        });
    };
}

// The same for callers outside the model: `tensors(ctx, out, cap)` is its *_kv_tensors function.
template <typename Ctx>
inline void keep_words(core_beam_decode::Config& cfg, Ctx* ctx, int (*tensors)(Ctx*, ggml_tensor**, int)) {
    std::vector<ggml_tensor*> kv((size_t)tensors(ctx, nullptr, 0));
    tensors(ctx, kv.data(), (int)kv.size());
    if (!kv.empty())
        keep_words(cfg, kv);
}

} // namespace core_kv_slots
