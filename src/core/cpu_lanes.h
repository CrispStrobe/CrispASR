// core/cpu_lanes.h: vectors of 4, 8 or 16 floats for code that is written once and compiled for several CPUs.
//
// GCC and Clang have the arithmetic operators for such types on every CPU. A template on the vector type is inlined into one
// function per instruction set, see cpu_mamba.h. Other compilers get one float at a time. Arguments are references, because
// passing wide vectors by value depends on the instruction set of the caller.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#define CRISPASR_LANES_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define CRISPASR_LANES_INLINE __forceinline
#else
#define CRISPASR_LANES_INLINE inline
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#define CRISPASR_LANES_X86 1 // functions with target("avx2,fma") and target("avx512f") can be compiled
#else
#define CRISPASR_LANES_X86 0
#endif

namespace core_cpu_lanes {

#if defined(__GNUC__) || defined(__clang__)
typedef float Lanes4 __attribute__((vector_size(16)));
typedef float Lanes8 __attribute__((vector_size(32)));
typedef float Lanes16 __attribute__((vector_size(64)));
template <class V> struct Bits;
template <> struct Bits<Lanes4> {
    typedef int32_t type __attribute__((vector_size(16)));
};
template <> struct Bits<Lanes8> {
    typedef int32_t type __attribute__((vector_size(32)));
};
template <> struct Bits<Lanes16> {
    typedef int32_t type __attribute__((vector_size(64)));
};

template <class V> CRISPASR_LANES_INLINE void absolute(V& y, const V& x) {
    y = (V)((typename Bits<V>::type)x & 0x7fffffff);
}

// exp(x) for x <= 0, relative error a few 1e-7, and 0 below -87
template <class V> CRISPASR_LANES_INLINE void exp_nonpositive(V& y, const V& x) {
    typedef typename Bits<V>::type I;
    const I in_range = (I)(x > -87.0f);
    const V v = (V)((I)x & in_range);
    const V shifted = v * 1.44269504f + 12582912.0f; // the nearest integer ends up in the lowest bits
    const V k = shifted - 12582912.0f;
    const V r = (v - k * 0.693359375f) - k * -2.12194440e-4f;
    const V p =
        1.0f +
        r * (1.0f + r * (0.5f + r * (1.6666667e-1f + r * (4.1666667e-2f + r * (8.3333333e-3f + r * 1.3888889e-3f)))));
    const V scale = (V)(((I)shifted << 23) + (127 << 23));
    y = (V)((I)(p * scale) & in_range);
}
#else
typedef float Lanes4;

template <class V> CRISPASR_LANES_INLINE void absolute(V& y, const V& x) {
    y = std::fabs(x);
}

template <class V> CRISPASR_LANES_INLINE void exp_nonpositive(V& y, const V& x) {
    y = x > -87.0f ? std::exp(x) : 0.0f;
}
#endif

template <class V> CRISPASR_LANES_INLINE void load(V& v, const float* from) {
    std::memcpy(&v, from, sizeof(V));
}

template <class V> CRISPASR_LANES_INLINE void store(float* to, const V& v) {
    std::memcpy(to, &v, sizeof(V));
}

// x / (1 + exp(-x))
template <class V> CRISPASR_LANES_INLINE void silu(V& y, const V& x) {
    V size, e;
    absolute(size, x);
    const V negative = 0.0f - size;
    exp_nonpositive(e, negative);
    y = 0.5f * (x + size) - size * (e / (1.0f + e));
}

// log(1 + exp(x))
template <class V> CRISPASR_LANES_INLINE void softplus(V& y, const V& x) {
    V size, e;
    absolute(size, x);
    const V negative = 0.0f - size;
    exp_nonpositive(e, negative);
    // log(1 + e) = 2 atanh(e / (2 + e))
    const V z = e / (2.0f + e), t = z * z;
    const V series =
        1.0f +
        t * (3.3333333e-1f +
             t * (0.2f + t * (1.4285714e-1f +
                              t * (1.1111111e-1f + t * (9.0909091e-2f + t * (7.6923077e-2f + t * 6.6666667e-2f))))));
    y = 0.5f * (x + size) + 2.0f * z * series;
}

} // namespace core_cpu_lanes
