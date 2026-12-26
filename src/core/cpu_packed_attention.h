// core/cpu_packed_attention.h — attention for hand-written CPU loops, with keys and values that stay for several queries.
//
//   out[q, h] = softmax_t(scale * Q[q, h] . K[t, h]) * V[t, h],   Q, K and V as [frames][heads * head_dim] in F32
//
// Keys and values are packed once per head for the tiles of core/cpu_packed_conv1d.h (AVX-512, AVX2, NEON). All queries go
// through both products together, so a beam search reads an encoder's keys and values once per step, not once per beam.
#pragma once

#include "core/cpu_packed_conv1d.h"
#include "core/cpu_softmax.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace core_cpu_attn {

static inline bool packed_available() {
    return core_cpu_conv1d::best_isa() != core_cpu_conv1d::Isa::scalar;
}

namespace detail {

// s[t] = scale * q . K[t] for all rows, `stride` floats apart
inline void row_scores(const float* q, const float* K, std::int64_t n, std::int64_t dim, std::int64_t stride,
                       float scale, float* s) {
    for (std::int64_t t = 0; t < n; t++, K += stride) {
        constexpr std::int64_t kLanes = 8;
        float sum[kLanes] = {}, rest = 0.0f;
        std::int64_t i = 0;
        for (; i + kLanes <= dim; i += kLanes)
            for (std::int64_t l = 0; l < kLanes; l++)
                sum[l] += q[i + l] * K[i + l];
        for (; i < dim; i++)
            rest += q[i] * K[i];
        for (const float v : sum)
            rest += v;
        s[t] = scale * rest;
    }
}

// out = sum_t p[t] * V[t]
inline void row_mix(const float* p, const float* V, std::int64_t n, std::int64_t dim, std::int64_t stride, float* out) {
    std::fill_n(out, dim, 0.0f);
    for (std::int64_t t = 0; t < n; t++, V += stride)
        for (std::int64_t i = 0; i < dim; i++)
            out[i] += p[t] * V[i];
}

#if CRISPASR_CPU_SOFTMAX_X86
__attribute__((target("avx2,fma"))) inline void row_scores_avx2(const float* q, const float* K, std::int64_t n,
                                                                std::int64_t dim, std::int64_t stride, float scale,
                                                                float* s) {
    for (std::int64_t t = 0; t < n; t++, K += stride) {
        __m256 a = _mm256_setzero_ps(), b = a;
        std::int64_t i = 0;
        for (; i + 16 <= dim; i += 16) {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), _mm256_loadu_ps(K + i), a);
            b = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8), _mm256_loadu_ps(K + i + 8), b);
        }
        float lanes[8], rest = 0.0f;
        _mm256_storeu_ps(lanes, _mm256_add_ps(a, b));
        for (; i < dim; i++)
            rest += q[i] * K[i];
        for (const float v : lanes)
            rest += v;
        s[t] = scale * rest;
    }
}

__attribute__((target("avx2,fma"))) inline void row_mix_avx2(const float* p, const float* V, std::int64_t n,
                                                             std::int64_t dim, std::int64_t stride, float* out) {
    std::int64_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        for (std::int64_t t = 0; t < n; t++) {
            const __m256 w = _mm256_set1_ps(p[t]);
            const float* v = V + t * stride + i;
            a = _mm256_fmadd_ps(w, _mm256_loadu_ps(v), a);
            b = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + 8), b);
            c = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + 16), c);
            d = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + 24), d);
        }
        _mm256_storeu_ps(out + i, a);
        _mm256_storeu_ps(out + i + 8, b);
        _mm256_storeu_ps(out + i + 16, c);
        _mm256_storeu_ps(out + i + 24, d);
    }
    for (; i < dim; i++) {
        float sum = 0.0f;
        for (std::int64_t t = 0; t < n; t++)
            sum += p[t] * V[t * stride + i];
        out[i] = sum;
    }
}
#endif

} // namespace detail

// One query over the n frames of a history that grows with every step, so packing would not pay: `scores` has room for n
// values. All CPUs.
inline void attend_rows(const float* q, const float* K, const float* V, std::int64_t n, std::int64_t head_dim,
                        std::int64_t stride, float scale, float* scores, float* out) {
#if CRISPASR_CPU_SOFTMAX_X86
    static const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (avx2) {
        detail::row_scores_avx2(q, K, n, head_dim, stride, scale, scores);
        core_cpu_softmax::softmax(scores, n);
        detail::row_mix_avx2(scores, V, n, head_dim, stride, out);
        return;
    }
#endif
    detail::row_scores(q, K, n, head_dim, stride, scale, scores);
    core_cpu_softmax::softmax(scores, n);
    detail::row_mix(scores, V, n, head_dim, stride, out);
}

class PackedAttention {
public:
    // Reads K and V, `stride` floats from frame to frame. False: nothing to do, or no tiles for this CPU.
    bool set(const float* K, const float* V, int frames, int heads, int head_dim, int stride, int n_threads) {
        ready_ = false;
        if (!packed_available() || frames <= 0 || heads <= 0 || head_dim <= 0)
            return false;
        frames_ = frames;
        head_dim_ = head_dim;
        heads_.resize((std::size_t)heads);
        core_parallel::for_each_chunk_work(
            heads, n_threads, (std::uint64_t)frames * head_dim * 8, 1u << 20, [&](int begin, int end) {
                for (int h = begin; h < end; h++) {
                    const float* k = K + (std::size_t)h * head_dim;
                    const float* v = V + (std::size_t)h * head_dim;
                    pack(heads_[(std::size_t)h].keys, head_dim, frames,
                         [&](int dim, int t) { return k[(std::size_t)t * stride + dim]; });
                    pack(heads_[(std::size_t)h].values, frames, head_dim,
                         [&](int t, int dim) { return v[(std::size_t)t * stride + dim]; });
                }
            });
        ready_ = true;
        return true;
    }

    bool ready() const { return ready_; }

    // Q and out: [queries][stride]
    void run(const float* Q, float* out, int queries, int stride, float scale, int n_threads) const {
        constexpr int step = 40; // a multiple of the rows of every tile
        const int parts = (queries + step - 1) / step;
        const int heads = (int)heads_.size();
        const std::uint64_t work = (std::uint64_t)std::min(step, queries) * frames_ * head_dim_ * 2;
        core_parallel::for_each_chunk_work(heads * parts, n_threads, work, 1u << 18, [&](int begin, int end) {
            const std::size_t score_columns = (std::size_t)heads_[0].keys.output_channels;
            const std::size_t value_columns = (std::size_t)heads_[0].values.output_channels;
            const std::size_t D = (std::size_t)head_dim_, T = (std::size_t)frames_;
            std::vector<float> q(step * D), scores(step * score_columns), result(step * value_columns);
            for (int i = begin; i < end; i++) {
                const int h = i / parts;
                const int first = i % parts * step;
                const int rows = std::min(step, queries - first);
                const std::size_t offset = (std::size_t)first * stride + (std::size_t)h * D;
                for (std::size_t r = 0; r < (std::size_t)rows; r++)
                    for (std::size_t j = 0; j < D; j++)
                        q[r * D + j] = scale * Q[offset + r * stride + j];
                heads_[(std::size_t)h].keys.run_rows(q.data(), scores.data(), rows, 0, rows);
                for (std::size_t r = 0; r < (std::size_t)rows; r++) {
                    core_cpu_softmax::softmax(scores.data() + r * score_columns, frames_);
                    std::memmove(scores.data() + r * T, scores.data() + r * score_columns, T * sizeof(float));
                }
                heads_[(std::size_t)h].values.run_rows(scores.data(), result.data(), rows, 0, rows);
                for (std::size_t r = 0; r < (std::size_t)rows; r++)
                    std::memcpy(out + offset + r * stride, result.data() + r * value_columns, D * sizeof(float));
            }
        });
    }

private:
    struct Head {
        core_cpu_conv1d::PackedConv1d keys;   // head_dim -> frames
        core_cpu_conv1d::PackedConv1d values; // frames -> head_dim
    };

    template <class At> // at(input, output)
    static void pack(core_cpu_conv1d::PackedConv1d& m, int inputs, int outputs, At at) {
        m.isa = core_cpu_conv1d::best_isa();
        m.width = core_cpu_conv1d::isa_width(m.isa);
        m.use_fused();
        const int W = m.width;
        const int blocks = (outputs + W - 1) / W;
        m.kernel = 1;
        m.input_channels = inputs;
        m.output_channels = blocks * W; // the last block is filled up with zeros
        m.weights.assign((std::size_t)inputs * blocks * W, 0.0f);
        m.bias.assign((std::size_t)blocks * W, 0.0f);
        for (int b = 0; b < blocks; b++) {
            const int lanes = std::min(W, outputs - b * W);
            float* w = m.weights.data() + (std::size_t)b * inputs * W;
            for (int i = 0; i < inputs; i++)
                for (int l = 0; l < lanes; l++)
                    w[(std::size_t)i * W + l] = at(i, b * W + l);
        }
    }

    std::vector<Head> heads_;
    int frames_ = 0;
    int head_dim_ = 0;
    bool ready_ = false;
};

} // namespace core_cpu_attn
