// core/cpu_relpos_attention.h — attention with relative positions (Transformer-XL, Conformer) as one CPU operation.
//
//   out[i] = sum_k softmax_k(((q[i] + u) . k[k] + (q[i] + v) . r[T-1-i+k]) * scale + mask[i][k]) * v[k]
//
// As a graph, the position scores are a table of T x (2T-1) per head, of which every query needs T values; it is copied,
// scaled and converted before the attention starts. Here every thread takes 40 queries at a time: both kinds of scores,
// softmax and the sum over the values stay in the cache, and only the T offsets in use are computed.
//
// plain_attention() is the same without the positions: attention between the frames of an encoder.
//
// clipped_attention() learned one vector per distance (w2v-BERT): softmax_k((q[i] . k[k] + q[i] . table[c]) * scale), where
// c = clamp(k - i, -left, right) + left. Each query meets the few vectors once; the distances only pick the products.
// VITS has such a table for the values, too: v[k] + value_table[c]. Its distances outside the window count nothing, which is
// a table with a row of zeros at both ends.
//
// block_attention() is attention() inside blocks of a fixed number of frames, with one table of positions for all heads
// (Shaw's, in Granite Speech): out[i] = sum_k softmax_k((q[i] . k[k] + q[i] . table[B-1-i+k]) * scale) * v[k].
//
// A ggml custom op, so only for graphs that run on the CPU backend. Needs a CPU with tiles in core/cpu_packed_conv1d.h.
#pragma once

#include "ggml.h"

#include "core/cpu_packed_conv1d.h"
#include "core/cpu_softmax.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace core_cpu_relpos {

inline bool available() {
    return core_cpu_conv1d::best_isa() != core_cpu_conv1d::Isa::scalar;
}

namespace detail {

// A matrix with `columns` columns and `rows` rows, packed so that conv.run_rows(x [n, rows]) gives x @ matrix. `value(r,
// c)`; columns are filled up with zeros to whole registers.
template <class Value> inline void pack(core_cpu_conv1d::PackedConv1d& conv, int rows, int columns, Value value) {
    conv.isa = core_cpu_conv1d::best_isa();
    conv.width = core_cpu_conv1d::isa_width(conv.isa);
    conv.use_fused();
    const int W = conv.width;
    conv.kernel = 1;
    conv.input_channels = rows;
    conv.output_channels = (columns + W - 1) / W * W;
    conv.weights.assign((std::size_t)rows * conv.output_channels, 0.0f);
    conv.bias.assign((std::size_t)conv.output_channels, 0.0f);
    for (int j = 0; j < columns; j += W) {
        float* to = conv.weights.data() + (std::size_t)j * rows;
        const int lanes = std::min(W, columns - j);
        for (int r = 0; r < rows; r++)
            for (int l = 0; l < lanes; l++)
                to[(std::size_t)r * W + l] = value(r, j + l);
    }
}

inline const float* row(const ggml_tensor* t, int64_t i1, int64_t i2 = 0, int64_t i3 = 0) {
    return (const float*)((const char*)t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]);
}

// src: q [d, T], k and v [head_dim, heads, T], r [d, 2T-1] or for all heads [head_dim, 2T-1] or none, bias_u and bias_v [d]
// or none, mask [T, T] or none.
// Without a mask all but r can have a dimension more, a batch. Without positions, too, there can be another number of
// queries, q [d, n].
// If left_plus_1 is not 0, r is the table [head_dim, left + 1 + right] of clipped_attention() and bias_u its value_table.
inline void op(ggml_tensor* dst, int ith, int nth, void* left_plus_1) {
    const ggml_tensor *q = dst->src[0], *k = dst->src[1], *v = dst->src[2], *mask = dst->src[6];
    const ggml_tensor* table = left_plus_1 ? dst->src[3] : nullptr;
    const ggml_tensor* value_table = left_plus_1 ? dst->src[4] : nullptr;
    const ggml_tensor* r = left_plus_1 ? nullptr : dst->src[3];
    const int left = (int)(intptr_t)left_plus_1 - 1, distances = table ? (int)table->ne[1] : 0;
    const float* bias_u = r && dst->src[4] ? (const float*)dst->src[4]->data : nullptr;
    const float* bias_v = r && dst->src[5] ? (const float*)dst->src[5]->data : nullptr;
    const int D = (int)k->ne[0], heads = (int)k->ne[1], T = (int)k->ne[2];
    const int n = (int)q->ne[1], batches = (int)q->ne[2];
    const float scale = 1.0f / std::sqrt((float)D);
    constexpr int step = 40; // a multiple of the rows of every tile

    // The queries of all heads one after the other: with 1, 2, 4 .. threads each head is packed once.
    const int64_t queries = (int64_t)batches * heads * n, first = queries * ith / nth, last = queries * (ith + 1) / nth;
    core_cpu_conv1d::PackedConv1d keys, positions, values, distance_values;
    std::vector<float> distance_weights, distance_out;
    if (value_table) {
        pack(distance_values, distances, D, [&](int p, int c) { return row(value_table, p)[c]; });
        distance_weights.resize((std::size_t)step * distances);
        distance_out.resize((std::size_t)step * distance_values.output_channels);
    }
    std::vector<float> query((std::size_t)step * D), scores, position_scores, out;
    for (int64_t at = first; at < last;) {
        const int batch = (int)(at / n / heads), h = (int)(at / n % heads), begin = (int)(at % n);
        const int end = (int)std::min<int64_t>(n, begin + last - at);
        at += end - begin;

        pack(keys, D, T, [&](int c, int t) { return row(k, h, t, batch)[c]; });
        const int r_head = r && r->ne[0] > D ? h : 0;
        const int low = T - end; // the positions these queries use: [T-1-(end-1), 2T-2-begin]
        if (r)
            pack(positions, D, 2 * T - 1 - begin - low, [&](int c, int p) { return row(r, low + p)[r_head * D + c]; });
        if (table)
            pack(positions, D, distances, [&](int c, int p) { return row(table, p)[c]; });
        const int stride = keys.output_channels; // T filled up
        pack(values, stride, D, [&](int t, int c) { return t < T ? row(v, h, t, batch)[c] : 0.0f; });
        scores.resize((std::size_t)step * stride);
        position_scores.resize((std::size_t)step * positions.output_channels);
        out.resize((std::size_t)step * values.output_channels);

        for (int q0 = begin; q0 < end; q0 += step) {
            const int rows = std::min(step, end - q0);
            const auto with_bias = [&](const float* bias) {
                for (int i = 0; i < rows; i++) {
                    const float* from = row(q, q0 + i, batch) + h * D;
                    for (int c = 0; c < D; c++)
                        query[(std::size_t)i * D + c] = from[c] + (bias ? bias[h * D + c] : 0.0f);
                }
            };
            with_bias(bias_u);
            keys.run_rows(query.data(), scores.data(), rows, 0, rows);
            if (table)
                positions.run_rows(query.data(), position_scores.data(), rows, 0, rows);
            if (r) {
                with_bias(bias_v);
                const int p0 = T - 1 - (q0 + rows - 1) - low, p1 = 2 * T - 1 - q0 - low, W = positions.width;
                positions.run_blocks(query.data(), position_scores.data(), rows, p0 / W, (p1 + W - 1) / W);
            }
            for (int i = 0; i < rows; i++) {
                float* s = scores.data() + (std::size_t)i * stride;
                if (r) {
                    const float* p =
                        position_scores.data() + (std::size_t)i * positions.output_channels + T - 1 - (q0 + i) - low;
                    for (int t = 0; t < T; t++)
                        s[t] = (s[t] + p[t]) * scale;
                } else if (table) {
                    const float* p = position_scores.data() + (std::size_t)i * positions.output_channels;
                    // the first distance up to key a, one distance per key up to b, the last one for the rest
                    const int zero = q0 + i - left, a = std::min(T, std::max(0, zero)),
                              b = std::min(T, zero + distances);
                    for (int t = 0; t < a; t++)
                        s[t] = (s[t] + p[0]) * scale;
                    for (int t = a; t < b; t++)
                        s[t] = (s[t] + p[t - zero]) * scale;
                    for (int t = std::max(a, b); t < T; t++)
                        s[t] = (s[t] + p[distances - 1]) * scale;
                } else {
                    for (int t = 0; t < T; t++)
                        s[t] *= scale;
                }
                if (mask) {
                    const float* m = row(mask, q0 + i);
                    for (int t = 0; t < T; t++)
                        s[t] += m[t];
                }
                core_cpu_softmax::softmax(s, T);
                std::fill(s + T, s + stride, 0.0f);
                if (value_table) { // the weight of each distance
                    float* w = distance_weights.data() + (std::size_t)i * distances;
                    std::fill_n(w, distances, 0.0f);
                    const int zero = q0 + i - left;
                    for (int t = 0; t < T; t++)
                        w[std::min(std::max(t - zero, 0), distances - 1)] += s[t];
                }
            }
            values.run_rows(scores.data(), out.data(), rows, 0, rows);
            if (value_table) {
                distance_values.run_rows(distance_weights.data(), distance_out.data(), rows, 0, rows);
                for (int i = 0; i < rows; i++)
                    for (int c = 0; c < D; c++)
                        out[(std::size_t)i * values.output_channels + c] +=
                            distance_out[(std::size_t)i * distance_values.output_channels + c];
            }
            for (int i = 0; i < rows; i++)
                std::copy_n(out.data() + (std::size_t)i * values.output_channels, D,
                            (float*)((char*)dst->data + (q0 + i) * dst->nb[1] + batch * dst->nb[2]) + h * D);
        }
    }
}

} // namespace detail

// q [d, T], k and v [head_dim, heads, T], r [d, 2T-1] with the offsets T-1 .. -(T-1), bias_u and bias_v with d values,
// mask [T, T] added to the scores or null -> [d, T]. All F32.
inline ggml_tensor* attention(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* r,
                              ggml_tensor* bias_u, ggml_tensor* bias_v, ggml_tensor* mask) {
    const int64_t d = q->ne[0], T = q->ne[1];
    const auto f32 = [&](ggml_tensor* t) { return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx, t, GGML_TYPE_F32); };
    ggml_tensor* args[] = {q, k, v, r, r ? f32(bias_u) : nullptr, r ? f32(bias_v) : nullptr, mask};
    GGML_ASSERT(k->ne[0] * k->ne[1] == d && k->ne[2] == T && ggml_are_same_shape(k, v));
    GGML_ASSERT(!r || (r->ne[0] == d && r->ne[1] == 2 * T - 1));
    GGML_ASSERT(!r || (ggml_nelements(bias_u) == d && ggml_nelements(bias_v) == d));
    GGML_ASSERT(!mask || (mask->ne[0] == T && mask->ne[1] == T && ggml_nelements(mask) == T * T));
    for (const ggml_tensor* t : args)
        GGML_ASSERT(!t || (t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float)));
    return ggml_custom_4d(ctx, GGML_TYPE_F32, d, T, 1, 1, args, mask ? 7 : 6, detail::op, GGML_N_TASKS_MAX, nullptr);
}

// q, k and v as above, table and value_table [head_dim, left + 1 + right] F32 for all heads
inline ggml_tensor* clipped_attention(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                                      ggml_tensor* table, int left, ggml_tensor* value_table = nullptr) {
    const int64_t d = q->ne[0], T = q->ne[1];
    ggml_tensor* args[] = {q, k, v, table, value_table};
    GGML_ASSERT(k->ne[0] * k->ne[1] == d && k->ne[2] == T && ggml_are_same_shape(k, v));
    GGML_ASSERT(table->ne[0] == k->ne[0] && left >= 0 && left < table->ne[1]);
    GGML_ASSERT(!value_table || ggml_are_same_shape(table, value_table));
    for (const ggml_tensor* t : args)
        GGML_ASSERT(!t || (t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float)));
    return ggml_custom_4d(ctx, GGML_TYPE_F32, d, T, 1, 1, args, value_table ? 5 : 4, detail::op, GGML_N_TASKS_MAX,
                          (void*)(intptr_t)(left + 1));
}

// softmax(q . k / sqrt(head_dim) + mask) * v, the shapes as above
inline ggml_tensor* plain_attention(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                                    ggml_tensor* mask = nullptr) {
    return attention(ctx, q, k, v, nullptr, nullptr, nullptr, mask);
}

// The same for a batch, and with any number of queries: q [d, n, B], k and v [head_dim, heads, T, B] -> [d, n, B]
inline ggml_tensor* batched_attention(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v) {
    ggml_tensor* args[] = {q, k, v};
    GGML_ASSERT(k->ne[0] * k->ne[1] == q->ne[0] && k->ne[3] == q->ne[2] && q->ne[3] == 1 && ggml_are_same_shape(k, v));
    for (const ggml_tensor* t : args)
        GGML_ASSERT(t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float));
    return ggml_custom_4d(ctx, GGML_TYPE_F32, q->ne[0], q->ne[1], q->ne[2], 1, args, 3, detail::op, GGML_N_TASKS_MAX,
                          nullptr);
}

// Attention inside blocks of B frames, of which the last can be shorter: q [d, T], k and v [head_dim, heads, T],
// positions [head_dim, 2B-1] for all heads with the offsets B-1 .. -(B-1) of query to key -> [d, T]. All F32.
inline ggml_tensor* block_attention(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                                    ggml_tensor* positions, int B) {
    const int64_t D = k->ne[0], heads = k->ne[1], T = k->ne[2], d = q->ne[0];
    GGML_ASSERT(D * heads == d && q->ne[1] == T && ggml_are_same_shape(k, v) && B > 0);
    GGML_ASSERT(positions->ne[0] == D && positions->ne[1] == 2 * (int64_t)B - 1);
    for (const ggml_tensor* t : {q, k, v, positions})
        GGML_ASSERT(t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float));
    // `count` blocks of `frames` frames from frame `first` on
    const auto blocks = [&](int64_t first, int64_t frames, int64_t count) {
        const auto part = [&](ggml_tensor* t) {
            return ggml_view_4d(ctx, t, D, heads, frames, count, t->nb[1], t->nb[2], t->nb[2] * frames,
                                t->nb[2] * first);
        };
        ggml_tensor* args[] = {
            ggml_view_3d(ctx, q, d, frames, count, q->nb[1], q->nb[1] * frames, q->nb[1] * first), part(k), part(v),
            ggml_view_2d(ctx, positions, D, 2 * frames - 1, positions->nb[1], positions->nb[1] * (B - frames))};
        ggml_tensor* out =
            ggml_custom_4d(ctx, GGML_TYPE_F32, d, frames, count, 1, args, 4, detail::op, GGML_N_TASKS_MAX, nullptr);
        return ggml_reshape_2d(ctx, out, d, frames * count);
    };
    const int64_t whole = T / B, rest = T % B;
    ggml_tensor* out = whole ? blocks(0, B, whole) : nullptr;
    if (!rest)
        return out;
    ggml_tensor* last = blocks(whole * B, rest, 1);
    return out ? ggml_concat(ctx, out, last, 1) : last;
}

} // namespace core_cpu_relpos
