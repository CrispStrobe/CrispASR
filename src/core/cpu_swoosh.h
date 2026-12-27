// core/cpu_swoosh.h: the activation of Zipformer models, log(1 + exp(x - offset)) - 0.08 x - shift, as one CPU operation.
//
// ggml_softplus calls expf() and logf() for every value, and the rest took three more passes. A ggml custom op, so only for
// graphs that run on the CPU backend.
#pragma once

#include "ggml.h"

#include "core/cpu_lanes.h"

#include <algorithm>
#include <cstdint>

namespace core_cpu_swoosh {

struct Swoosh {
    float offset, shift;
};
constexpr Swoosh kLeft = {4.0f, 0.035f}, kRight = {1.0f, 0.313261687f}; // SwooshL, SwooshR

namespace detail {

template <class V> CRISPASR_LANES_INLINE void rows(const float* x, float* y, int64_t n, const Swoosh& s) {
    constexpr int64_t W = sizeof(V) / sizeof(float);
    for (int64_t i = 0; i < n; i += W) {
        const std::size_t bytes = (std::size_t)std::min(W, n - i) * sizeof(float);
        V v = V{}, z;
        std::memcpy(&v, x + i, bytes);
        const V moved = v - s.offset;
        core_cpu_lanes::softplus(z, moved);
        const V out = z - 0.08f * v - s.shift;
        std::memcpy(y + i, &out, bytes);
    }
}

#if CRISPASR_LANES_X86
__attribute__((target("avx2,fma"))) inline void rows_avx2(const float* x, float* y, int64_t n, const Swoosh& s) {
    rows<core_cpu_lanes::Lanes8>(x, y, n, s);
}
__attribute__((target("avx512f"))) inline void rows_avx512(const float* x, float* y, int64_t n, const Swoosh& s) {
    rows<core_cpu_lanes::Lanes16>(x, y, n, s);
}
#endif

} // namespace detail

inline void run(const float* x, float* y, int64_t n, const Swoosh& s) {
#if CRISPASR_LANES_X86
    static const int width = __builtin_cpu_supports("avx512f")                                 ? 16
                             : __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? 8
                                                                                               : 4;
    if (width == 16)
        return detail::rows_avx512(x, y, n, s);
    if (width == 8)
        return detail::rows_avx2(x, y, n, s);
#endif
    detail::rows<core_cpu_lanes::Lanes4>(x, y, n, s);
}

// x F32, contiguous. `s` must live as long as the graph: kLeft or kRight.
inline ggml_tensor* swoosh(ggml_context* ctx, ggml_tensor* x, const Swoosh& s) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    ggml_tensor* args[] = {x};
    return ggml_custom_4d(
        ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3], args, 1,
        [](ggml_tensor* dst, int ith, int nth, void* userdata) {
            const int64_t blocks = (ggml_nelements(dst) + 15) / 16, from = blocks * ith / nth * 16,
                          to = std::min(blocks * (ith + 1) / nth * 16, ggml_nelements(dst));
            if (from < to)
                run((const float*)dst->src[0]->data + from, (float*)dst->data + from, to - from,
                    *static_cast<const Swoosh*>(userdata));
        },
        GGML_N_TASKS_MAX, const_cast<Swoosh*>(&s));
}

} // namespace core_cpu_swoosh
