// core/cpu_leaky_relu.h: ggml_leaky_relu() on all threads.
//
// ggml computes it on one thread, an eighth of the time of a vocoder on four. Same formula, same bits.
// This is a ggml custom op, so only for graphs that run on the CPU backend; elsewhere it is ggml's own.

#pragma once

#include "ggml.h"

#include <cstdint>
#include <cstring>

namespace core_cpu_leaky_relu {

inline void leaky_relu(const float* x, float* y, int64_t n, float slope) {
    for (int64_t i = 0; i < n; i++)
        y[i] = (x[i] > 0.0f ? x[i] : 0.0f) + slope * (x[i] < 0.0f ? x[i] : 0.0f);
}

namespace detail {
// The slope travels in the bits of the pointer, so nothing has to outlive the graph.
inline void* pack(float slope) {
    uint32_t bits;
    std::memcpy(&bits, &slope, sizeof bits);
    return reinterpret_cast<void*>(static_cast<uintptr_t>(bits));
}

inline void op(ggml_tensor* dst, const ggml_tensor* x, int ith, int nth, void* userdata) {
    const uint32_t bits = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(userdata));
    float slope;
    std::memcpy(&slope, &bits, sizeof slope);
    const int64_t n = ggml_nelements(x), begin = n * ith / nth, end = n * (ith + 1) / nth;
    leaky_relu((const float*)x->data + begin, (float*)dst->data + begin, end - begin, slope);
}
} // namespace detail

inline ggml_tensor* leaky_relu(ggml_context* ctx, ggml_tensor* x, float slope, bool on_cpu) {
    if (!on_cpu || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x))
        return ggml_leaky_relu(ctx, x, slope, false);
    return ggml_map_custom1(ctx, x, detail::op, GGML_N_TASKS_MAX, detail::pack(slope));
}

} // namespace core_cpu_leaky_relu
