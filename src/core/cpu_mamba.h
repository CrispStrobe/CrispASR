// core/cpu_mamba.h: the selective scan of a Mamba layer (the first version, one step per state and channel) on the CPU.
//
// ggml's SSM_SCAN calls expf() for every state of every channel at every step, and takes the channels one by one. Here 64
// channels are next to each other in vectors and the states stay in the first cache. What comes before and after the scan is
// in the same operations: the short convolution with its bias and SiLU, the direct path D and the gate.
//
// ggml custom ops, so only for graphs that run on the CPU backend.

#pragma once

#include "core/cpu_lanes.h"
#include "core/cpu_packed_conv1d.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace core_cpu_mamba {

inline bool available() {
    return core_cpu_conv1d::best_isa() != core_cpu_conv1d::Isa::scalar;
}

namespace detail {

constexpr int kChannels = 64; // at a time

// One part of the work: `count` channels (the last vectors work on copies that are filled up) of one sequence.
struct Part {
    int64_t L;                               // steps
    int N, K, count;                         // states, taps, channels
    size_t row, rows;                        // distance of two steps in x, z, dt and y, and in B and C
    const float *x, *z, *dt, *B, *C, *D, *A; // A [N][kChannels]: the negative rates
    const float *w, *b;                      // [K][kChannels], [kChannels]
    float* y;
    float* state; // [N][kChannels]
};

template <class V> CRISPASR_LANES_INLINE void scan(const Part& p) {
    using namespace core_cpu_lanes;
    constexpr int W = sizeof(V) / sizeof(float);
    std::fill_n(p.state, (size_t)p.N * kChannels, 0.0f);
    float x[kChannels] = {}, z[kChannels] = {}, dt[kChannels] = {}, y[kChannels];
    for (int64_t t = 0; t < p.L; t++) {
        const float *B = p.B + t * p.rows, *C = p.C + t * p.rows;
        const float *from_x = p.x + t * p.row, *from_dt = p.dt + t * p.row, *from_z = p.z + t * 2 * p.row;
        float* to = p.y + t * p.row;
        if (p.count < kChannels) {
            std::copy_n(from_x, p.count, x), std::copy_n(from_dt, p.count, dt), std::copy_n(from_z, p.count, z);
            from_x = x, from_dt = dt, from_z = z, to = y;
        }
        for (int c = 0; c < kChannels; c += W) {
            V in, step, gate, sum, d;
            load(in, from_x + c);
            load(step, from_dt + c);
            load(gate, from_z + c);
            load(d, p.D + c);
            softplus(step, step);
            const V input = in * step;
            sum = in * d;
            for (int n = 0; n < p.N; n++) {
                V rate, decay, s;
                float* state = p.state + (size_t)n * kChannels + c;
                load(rate, p.A + (size_t)n * kChannels + c);
                load(s, state);
                const V exponent = step * rate;
                exp_nonpositive(decay, exponent);
                s = s * decay + input * B[n];
                store(state, s);
                sum = sum + s * C[n];
            }
            silu(gate, gate);
            const V out = sum * gate;
            store(to + c, out);
        }
        if (p.count < kChannels)
            std::copy_n(y, p.count, p.y + t * p.row);
    }
}

// y[t] = silu(b + sum over k of w[k] x[t - K + 1 + k])
template <class V> CRISPASR_LANES_INLINE void convolve(const Part& p) {
    using namespace core_cpu_lanes;
    constexpr int W = sizeof(V) / sizeof(float);
    std::vector<float> copy;
    const float* x = p.x;
    size_t row = 2 * p.row;
    if (p.count < kChannels) {
        copy.assign((size_t)p.L * kChannels, 0.0f);
        for (int64_t t = 0; t < p.L; t++)
            std::copy_n(p.x + t * row, p.count, copy.data() + t * kChannels);
        x = copy.data(), row = kChannels;
    }
    float y[kChannels];
    for (int64_t t = 0; t < p.L; t++) {
        float* to = p.count < kChannels ? y : p.y + t * p.row;
        for (int c = 0; c < kChannels; c += W) {
            V sum;
            load(sum, p.b + c);
            for (int k = (int)std::max<int64_t>(0, p.K - 1 - t); k < p.K; k++) {
                V v, w;
                load(v, x + (t - p.K + 1 + k) * row + c);
                load(w, p.w + (size_t)k * kChannels + c);
                sum = sum + v * w;
            }
            silu(sum, sum);
            store(to + c, sum);
        }
        if (p.count < kChannels)
            std::copy_n(y, p.count, p.y + t * p.row);
    }
}

#if CRISPASR_LANES_X86
__attribute__((target("avx2,fma"))) inline void scan_avx2(const Part& p) {
    scan<core_cpu_lanes::Lanes8>(p);
}
__attribute__((target("avx512f"))) inline void scan_avx512(const Part& p) {
    scan<core_cpu_lanes::Lanes16>(p);
}
__attribute__((target("avx2,fma"))) inline void convolve_avx2(const Part& p) {
    convolve<core_cpu_lanes::Lanes8>(p);
}
__attribute__((target("avx512f"))) inline void convolve_avx512(const Part& p) {
    convolve<core_cpu_lanes::Lanes16>(p);
}
#endif

inline void run(const Part& p, bool conv) {
#if CRISPASR_LANES_X86
    const core_cpu_conv1d::Isa isa = core_cpu_conv1d::best_isa();
    if (isa == core_cpu_conv1d::Isa::avx512f)
        return conv ? convolve_avx512(p) : scan_avx512(p);
    if (isa == core_cpu_conv1d::Isa::avx2)
        return conv ? convolve_avx2(p) : scan_avx2(p);
#endif
    conv ? convolve<core_cpu_lanes::Lanes4>(p) : scan<core_cpu_lanes::Lanes4>(p);
}

// Calls run(sequence, first channel, number of channels) for this thread's parts of S sequences with I channels.
template <class F> inline void parts(int64_t S, int64_t I, int ith, int nth, F run_part) {
    const int64_t blocks = (I + kChannels - 1) / kChannels, all = S * blocks;
    for (int64_t i = all * ith / nth; i < all * (ith + 1) / nth; i++) {
        const int64_t c = i % blocks * kChannels;
        run_part(i / blocks, c, (int)std::min<int64_t>(kChannels, I - c));
    }
}

inline float value(const ggml_tensor* t, int64_t i) {
    return t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t*)t->data)[i]) : ((const float*)t->data)[i];
}

// src: xz [2I, L, S], w [K, 1, I] or [K, I], b [I]
inline void convolve_op(ggml_tensor* dst, int ith, int nth, void*) {
    const ggml_tensor *xz = dst->src[0], *w = dst->src[1], *b = dst->src[2];
    const int64_t I = dst->ne[0], L = dst->ne[1];
    Part p{};
    p.L = L, p.K = (int)w->ne[0], p.row = (size_t)I;
    std::vector<float> weights((size_t)p.K * kChannels);
    float bias[kChannels];
    parts(dst->ne[2], I, ith, nth, [&](int64_t s, int64_t c, int count) {
        std::fill(weights.begin(), weights.end(), 0.0f);
        std::fill_n(bias, kChannels, 0.0f);
        for (int i = 0; i < count; i++) {
            bias[i] = value(b, c + i);
            for (int k = 0; k < p.K; k++)
                weights[(size_t)k * kChannels + i] = value(w, (c + i) * p.K + k);
        }
        p.count = count, p.w = weights.data(), p.b = bias;
        p.x = (const float*)xz->data + s * L * 2 * I + c;
        p.y = (float*)dst->data + s * L * I + c;
        run(p, true);
    });
}

// src: x [I, L, S], dt [I, L, S], xz [2I, L, S], bc [R + 2N, L, S], a_log [N, I], d [I]
inline void scan_op(ggml_tensor* dst, int ith, int nth, void*) {
    const ggml_tensor *x = dst->src[0], *dt = dst->src[1], *xz = dst->src[2], *bc = dst->src[3], *a_log = dst->src[4],
                      *d = dst->src[5];
    const int64_t I = dst->ne[0], L = dst->ne[1], columns = bc->ne[0];
    Part p{};
    p.L = L, p.N = (int)a_log->ne[0], p.row = (size_t)I, p.rows = (size_t)columns;
    std::vector<float> A((size_t)p.N * kChannels), state(A.size());
    float D[kChannels];
    int64_t rates_of = -1;
    parts(dst->ne[2], I, ith, nth, [&](int64_t s, int64_t c, int count) {
        if (rates_of != c) {
            std::fill(A.begin(), A.end(), 0.0f);
            std::fill_n(D, kChannels, 0.0f);
            for (int i = 0; i < count; i++) {
                D[i] = value(d, c + i);
                for (int n = 0; n < p.N; n++)
                    A[(size_t)n * kChannels + i] = -std::exp(value(a_log, (c + i) * p.N + n));
            }
            rates_of = c;
        }
        const size_t at = (size_t)(s * L * I + c);
        p.count = count, p.A = A.data(), p.D = D, p.state = state.data();
        p.x = (const float*)x->data + at, p.dt = (const float*)dt->data + at, p.y = (float*)dst->data + at;
        p.z = (const float*)xz->data + s * L * 2 * I + I + c;
        p.C = (const float*)bc->data + s * L * columns + columns - p.N, p.B = p.C - p.N;
        run(p, false);
    });
}

inline bool dense(const ggml_tensor* t) {
    return (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) && ggml_is_contiguous(t);
}

} // namespace detail

// silu(conv(x) + b) of the first half of xz [2I, L, S], a causal convolution of each channel: w [K, 1, I], b [I] -> [I, L, S]
inline ggml_tensor* conv_silu(ggml_context* g, ggml_tensor* xz, ggml_tensor* w, ggml_tensor* b) {
    const int64_t I = xz->ne[0] / 2;
    GGML_ASSERT(xz->type == GGML_TYPE_F32 && ggml_is_contiguous(xz) && xz->ne[3] == 1);
    GGML_ASSERT(detail::dense(w) && detail::dense(b) && ggml_nelements(w) == w->ne[0] * I && ggml_nelements(b) == I);
    ggml_tensor* args[] = {xz, w, b};
    return ggml_custom_4d(g, GGML_TYPE_F32, I, xz->ne[1], xz->ne[2], 1, args, 3, detail::convolve_op, GGML_N_TASKS_MAX,
                          nullptr);
}

// (scan(x) + d x) silu(z) for x [I, L, S] and dt [I, L, S] before its softplus. z is the second half of xz [2I, L, S], B and C
// are the last 2N rows of bc [R + 2N, L, S], the rates are -exp(a_log [N, I]). Every sequence starts with empty states.
inline ggml_tensor* scan_gated(ggml_context* g, ggml_tensor* x, ggml_tensor* dt, ggml_tensor* xz, ggml_tensor* bc,
                               ggml_tensor* a_log, ggml_tensor* d) {
    const int64_t I = x->ne[0], L = x->ne[1], S = x->ne[2];
    ggml_tensor* args[] = {x, dt, xz, bc, a_log, d};
    for (int i = 0; i < 4; i++)
        GGML_ASSERT(args[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(args[i]) && args[i]->ne[1] == L &&
                    args[i]->ne[2] == S && args[i]->ne[3] == 1);
    GGML_ASSERT(dt->ne[0] == I && xz->ne[0] == 2 * I && bc->ne[0] >= 2 * a_log->ne[0]);
    GGML_ASSERT(detail::dense(a_log) && detail::dense(d) && a_log->ne[1] == I && ggml_nelements(d) == I);
    return ggml_custom_4d(g, GGML_TYPE_F32, I, L, S, 1, args, 6, detail::scan_op, GGML_N_TASKS_MAX, nullptr);
}

} // namespace core_cpu_mamba
