// core/cpu_fast_conv1d.h — long 1-D convolutions with about a third of the multiplications.
//
// Winograd's scheme (Toom-Cook): M output frames of a kernel of R taps are a product of two polynomials, taken at
// N = M + R - 1 points. At each point the convolution over C_in channels is one matrix product, so N products do the work
// of M * R. Longer kernels are cut into pieces of R taps that share the transformed input; here M is a multiple of R or
// there is one piece. The products at one point are a short convolution over blocks of M frames: the tiles of
// core/cpu_packed_conv1d.h compute them.
//
//   taps       M  R  points  multiplications against the plain convolution
//   3          6  3    8     0.44
//   7          5  7   11     0.31
//   4 to 6     6  6   11     0.46 to 0.31
//   8 to 12    6  6   11     0.46 to 0.31
//
// The points tan(pi * i / N) keep the rounding small: measured 2 to 7 times that of the plain sum, a relative 1e-6.
// Not the bits of the plain convolution, but the same with any number of threads.
//
// The transformed weights are kept (FastWeights), except in the browser, where memory is scarce: there every call
// transforms them.
#pragma once

#include "core/cpu_packed_conv1d.h"
#include "core/parallel_for.h"
#include "core/thread_object.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#define CRISPASR_CPU_FAST_CONV1D_X86 1
#else
#define CRISPASR_CPU_FAST_CONV1D_X86 0
#endif
#if defined(__GNUC__) || defined(__clang__)
#define CRISPASR_CPU_FAST_CONV1D_INLINE inline __attribute__((always_inline))
#else
#define CRISPASR_CPU_FAST_CONV1D_INLINE inline
#endif

namespace core_cpu_conv1d {

namespace detail {

// Points: 0, then pairs +a and -a, then infinity if N is even. A pair needs half the work: the even and the odd
// terms, once added and once subtracted.
template <int M, int R> struct FastTransform {
    static constexpr int N = M + R - 1, pairs = (N - 1) / 2;
    static constexpr bool infinity = N % 2 == 0;
    float input[N][N];  // [point][frame]
    float kernel[N][R]; // [point][tap]
    float output[N][M]; // [point][frame]

    FastTransform() {
        double point[N] = {}, a[N][2 * N] = {};
        for (int i = 0; i < pairs; i++) {
            point[1 + 2 * i] = std::tan(3.14159265358979323846 * (i + 1) / N);
            point[2 + 2 * i] = -point[1 + 2 * i];
        }
        const auto power = [&](int p, int degree, int highest) { // of the point at infinity: the highest term
            if (infinity && p == N - 1)
                return degree == highest ? 1.0 : 0.0;
            return degree == 0 ? 1.0 : std::pow(point[p], degree);
        };
        // The input transform is the inverse of the matrix [degree][point] of powers.
        for (int s = 0; s < N; s++) {
            for (int p = 0; p < N; p++)
                a[s][p] = power(p, s, N - 1);
            a[s][N + s] = 1.0;
        }
        for (int col = 0; col < N; col++) {
            int pivot = col;
            for (int s = col + 1; s < N; s++)
                if (std::fabs(a[s][col]) > std::fabs(a[pivot][col]))
                    pivot = s;
            for (int j = 0; j < 2 * N; j++)
                std::swap(a[col][j], a[pivot][j]);
            for (int j = 2 * N - 1; j >= col; j--)
                a[col][j] /= a[col][col];
            for (int s = 0; s < N; s++)
                if (s != col)
                    for (int j = 2 * N - 1; j >= col; j--)
                        a[s][j] -= a[s][col] * a[col][j];
        }
        for (int p = 0; p < N; p++) {
            double scale = 0.0; // to the kernel, so that no point has large values
            for (int s = 0; s < N; s++)
                scale = std::max(scale, std::fabs(a[p][N + s]));
            for (int s = 0; s < N; s++)
                input[p][s] = (float)(a[p][N + s] / scale);
            for (int k = 0; k < R; k++)
                kernel[p][k] = (float)(power(p, k, R - 1) * scale);
            for (int j = 0; j < M; j++)
                output[p][j] = (float)power(p, j, M - 1);
        }
    }
    static const FastTransform& get() {
        static const FastTransform t;
        return t;
    }
};

// to[point] = the sum over `terms` rows of matrix[point][term] * from[term], n values each. The matrix has the symmetry
// of the points: a pair differs only in the sign of its odd terms.
template <int N, int Terms>
CRISPASR_CPU_FAST_CONV1D_INLINE void to_points_body(const float (*matrix)[Terms], const float* const* from,
                                                    float* const* to, int n) {
    constexpr int pairs = (N - 1) / 2;
    const auto one = [&](int p, int first) { // zero takes even terms only, infinity those of its degree's parity
        const float* m = matrix[p];
        float* y = to[p];
        for (int c = 0; c < n; c++) {
            float sum = 0.0f;
            for (int k = first; k < Terms; k += 2)
                sum += m[k] * from[k][c];
            y[c] = sum;
        }
    };
    one(0, 0);
    if (N % 2 == 0)
        one(N - 1, (Terms - 1) % 2);
    for (int i = 0; i < pairs; i++) {
        const float* m = matrix[1 + 2 * i];
        float *plus = to[1 + 2 * i], *minus = to[2 + 2 * i];
        for (int c = 0; c < n; c++) {
            float even = 0.0f, odd = 0.0f;
            for (int k = 0; k < Terms; k += 2)
                even += m[k] * from[k][c];
            for (int k = 1; k < Terms; k += 2)
                odd += m[k] * from[k][c];
            plus[c] = even + odd;
            minus[c] = even - odd;
        }
    }
}

// to[frame] = bias + the sum over the points of matrix[point][frame] * from[point], n <= kFastGroup
constexpr int kFastGroup = 48;
template <int N, int M>
CRISPASR_CPU_FAST_CONV1D_INLINE void from_points_body(const float (*matrix)[M], const float* const* from,
                                                      const float* bias, float* const* to, int n) {
    constexpr int pairs = (N - 1) / 2;
    float parts[2][pairs][kFastGroup]; // for even and for odd frames
    for (int i = 0; i < pairs; i++)
        for (int c = 0; c < n; c++) {
            parts[0][i][c] = from[1 + 2 * i][c] + from[2 + 2 * i][c];
            parts[1][i][c] = from[1 + 2 * i][c] - from[2 + 2 * i][c];
        }
    for (int j = 0; j < M; j++) {
        float* y = to[j];
        if (!y)
            continue;
        const auto& part = parts[j % 2];
        // zero has a value for the first frame only, infinity for the last
        const float* end = j == 0 ? from[0] : N % 2 == 0 && j == M - 1 ? from[N - 1] : nullptr;
        for (int c = 0; c < n; c++) {
            float sum = bias[c];
            for (int i = 0; i < pairs; i++)
                sum += matrix[1 + 2 * i][j] * part[i][c];
            y[c] = sum;
        }
        for (int c = 0; end && c < n; c++)
            y[c] += end[c];
    }
}

// The same code for the instructions of the CPU; x86 builds may assume only SSE2.
#define CRISPASR_CPU_FAST_CONV1D_FORMS(name, attribute)                                                                \
    template <int N, int Terms>                                                                                        \
    attribute inline void to_points_##name(const float(*matrix)[Terms], const float* const* from, float* const* to,    \
                                           int n) {                                                                    \
        to_points_body<N, Terms>(matrix, from, to, n);                                                                 \
    }                                                                                                                  \
    template <int N, int M>                                                                                            \
    attribute inline void from_points_##name(const float(*matrix)[M], const float* const* from, const float* bias,     \
                                             float* const* to, int n) {                                                \
        from_points_body<N, M>(matrix, from, bias, to, n);                                                             \
    }
CRISPASR_CPU_FAST_CONV1D_FORMS(any, )
#if CRISPASR_CPU_FAST_CONV1D_X86
CRISPASR_CPU_FAST_CONV1D_FORMS(avx2, __attribute__((target("avx2,fma"))))
CRISPASR_CPU_FAST_CONV1D_FORMS(avx512, __attribute__((target("avx512f"))))
#endif
#undef CRISPASR_CPU_FAST_CONV1D_FORMS

template <int N, int Terms>
inline void to_points(Isa isa, const float (*matrix)[Terms], const float* const* from, float* const* to, int n) {
#if CRISPASR_CPU_FAST_CONV1D_X86
    if (isa == Isa::avx512f)
        return to_points_avx512<N, Terms>(matrix, from, to, n);
    if (isa == Isa::avx2 && isa_available(Isa::avx2))
        return to_points_avx2<N, Terms>(matrix, from, to, n);
#endif
    (void)isa;
    to_points_any<N, Terms>(matrix, from, to, n);
}
template <int N, int M>
inline void from_points(Isa isa, const float (*matrix)[M], const float* const* from, const float* bias,
                        float* const* to, int n) {
#if CRISPASR_CPU_FAST_CONV1D_X86
    if (isa == Isa::avx512f)
        return from_points_avx512<N, M>(matrix, from, bias, to, n);
    if (isa == Isa::avx2 && isa_available(Isa::avx2))
        return from_points_avx2<N, M>(matrix, from, bias, to, n);
#endif
    (void)isa;
    from_points_any<N, M>(matrix, from, bias, to, n);
}

// Channels computed together: those of one tile
inline int fast_group(Isa isa) {
    switch (isa) {
    case Isa::avx512f:
        return kFastGroup;
    case Isa::avx2:
        return 16;
    case Isa::neon:
        return 16;
    default:
        return 8;
    }
}

constexpr int kFastStrip = 16; // input channels whose weights are transformed together, within the first cache

// Floats of scratch that transform_group() needs
inline size_t fast_weights_scratch(int K, int R, int C_in, int width) {
    return (size_t)width * C_in * K + (size_t)((K + R - 1) / R) * R * kFastStrip * width;
}

// The weights of output channels [o, o + n) at every point, to product[point]. Those have the shape already.
template <int M, int R>
inline void transform_group(Isa isa, const ggml_tensor* w, int o, int n, PackedConv1d* product, float* rows) {
    constexpr int N = FastTransform<M, R>::N, strip = kFastStrip;
    const auto& kernel_transform = FastTransform<M, R>::get().kernel;
    const int K = (int)w->ne[0], C_in = (int)w->ne[1], pieces = (K + R - 1) / R, width = product[0].width;
    const size_t c_in = (size_t)C_in, n_taps = (size_t)pieces * R * strip * width;
    float* const taps = rows + width * c_in * K;
    for (int b = 0; b * width < n; b++) {
        const int first = o + b * width, lanes = std::min(width, n - b * width);
        const float* weights = (const float*)w->data + first * c_in * K;
        if (w->type == GGML_TYPE_F16) {
            ggml_fp16_to_fp32_row((const ggml_fp16_t*)w->data + first * c_in * K, rows, lanes * c_in * K);
            weights = rows;
        }
        std::fill(taps, taps + n_taps, 0.0f);
        for (int i0 = 0; i0 < C_in; i0 += strip) {
            const int count = std::min(strip, C_in - i0);
            for (int i = 0; i < count; i++)
                for (int lane = 0; lane < lanes; lane++) {
                    const float* kernel = weights + (lane * c_in + i0 + i) * K;
                    for (int k = 0; k < K; k++)
                        taps[(k * strip + i) * width + lane] = kernel[k];
                }
            for (int piece = 0; piece < pieces; piece++) {
                const float* from[R];
                float* to[N];
                for (int k = 0; k < R; k++)
                    from[k] = taps + (piece * R + k) * strip * width;
                for (int p = 0; p < N; p++)
                    to[p] = product[p].weights.data() + (((size_t)b * pieces + piece) * c_in + i0) * width;
                to_points<N, R>(isa, kernel_transform, from, to, count * width);
            }
        }
    }
}

template <int M, int R>
inline void run_fast(const float* x, int T, const ggml_tensor* w, const PackedConv1d* kept, const float* bias, int left,
                     int dilation, float* y, int ith, int nth) {
    using Transform = FastTransform<M, R>;
    constexpr int N = Transform::N;
    const Transform& transform = Transform::get();
    const Isa isa = conv_isa();
    const int K = (int)w->ne[0], C_in = (int)w->ne[1], C_out = (int)w->ne[2], pieces = (K + R - 1) / R;
    const int group = fast_group(isa);
    const size_t c_in = (size_t)C_in;
    // Rows of blocks: row b * dilation + phase begins at frame (b * M) * dilation + phase.
    const int step = M * dilation, units = (T + step - 1) / step;
    const int first_unit = (int)((int64_t)units * ith / nth), last_unit = (int)((int64_t)units * (ith + 1) / nth);
    const int chunk = std::max(1, 192 / dilation); // units; one point of the input then fits the second cache
    if (first_unit >= last_unit)
        return;

    const int most = std::min(chunk, last_unit - first_unit), most_rows = (most + pieces - 1) * dilation;
    const int width = isa_width(resolve_isa(isa, group));
    constexpr size_t apart = 80; // floats that keep the values of two points off the same cache sets
    const size_t most_in = most_rows * c_in + apart, most_out = (size_t)most * dilation * group + apart;
    const size_t n_weights = kept ? 0 : fast_weights_scratch(K, R, C_in, width);
    // Kept by the thread: new pages for every call would cost as much as the transforms.
    static thread_local core_tls::object<std::vector<float>> scratch_object;
    std::vector<float>& scratch = *scratch_object;
    scratch.resize(std::max(scratch.size(), N * (most_in + most_out) + n_weights));
    float* const in = scratch.data();
    float* const out = in + N * most_in;
    float* const rows = out + N * most_out;
    const std::vector<float> zeros((size_t)std::max(C_in, group), 0.0f);
    PackedConv1d own[N];
    for (int p = 0; p < N && !kept; p++) { // their weights are written below, before every use
        own[p].shape(nullptr, pieces, C_in, group, dilation, 0);
        own[p].use_fused();
    }

    for (int unit = first_unit; unit < last_unit; unit += chunk) {
        const int blocks = std::min(chunk, last_unit - unit), rows_out = blocks * dilation;
        const int rows_in = (blocks + pieces - 1) * dilation;
        for (int row = 0; row < rows_in; row++) {
            const int64_t start = (int64_t)(unit + row / dilation) * step + row % dilation - left;
            const float* from[N];
            float* to[N];
            for (int i = 0; i < N; i++) {
                const int64_t t = start + (int64_t)i * dilation;
                from[i] = t >= 0 && t < T ? x + (size_t)t * c_in : zeros.data();
                to[i] = in + i * most_in + row * c_in;
            }
            to_points<N, N>(isa, transform.input, from, to, C_in);
        }
        for (int o = 0; o < C_out; o += group) {
            const int n = std::min(group, C_out - o);
            const int lanes_used = (n + width - 1) / width; // vectors of channels
            const PackedConv1d* const product = kept ? kept + o / group * N : own;
            if (!kept)
                transform_group<M, R>(isa, w, o, n, own, rows);
            for (int p = 0; p < N; p++)
                product[p].run_blocks(in + p * most_in, out + p * most_out, rows_in, 0, rows_out, 0, lanes_used);
            for (int row = 0; row < rows_out; row++) {
                const int64_t start = (int64_t)(unit + row / dilation) * step + row % dilation;
                const float* from[N];
                float* to[M];
                for (int p = 0; p < N; p++)
                    from[p] = out + p * most_out + (size_t)row * group;
                for (int j = 0; j < M; j++) {
                    const int64_t t = start + (int64_t)j * dilation;
                    to[j] = t < T ? y + (size_t)t * C_out + o : nullptr;
                }
                from_points<N, M>(isa, transform.output, from, bias ? bias + o : zeros.data(), to, n);
            }
        }
    }
}

} // namespace detail

// Whether conv1d_fast() is worth it, measured with 32 to 512 channels, 300 to 5000 frames and one thread. With kept
// weights it is 1.1 to 2.4 times as fast within these limits, with AVX2 and AVX-512 (NEON follows AVX2, unmeasured).
// They take memory for each weight but save time for each weight and frame, so inputs of few frames, as in the text
// parts of a model, stay with the plain convolution: below 2000 frames a megabyte would save less than 3 ms.
// In the browser, where both ways prepare their weights in every call, it is 1.1 to 2.3 times as fast.
inline bool fast_conv1d_pays(int kernel, int C_in, int C_out, int dilation, int64_t frames) {
    if (kernel < 3 || kernel > 12 || C_out < 16 || frames < 96 * (int64_t)dilation)
        return false;
    switch (conv_isa()) {
    case Isa::wasm:
        return kernel * C_in >= 160;
    case Isa::avx512f:
        return frames >= 2000 && (C_in >= 128 || kernel * C_in >= 640);
    default:
        return frames >= 2000 && (C_in >= 128 || kernel * C_in >= 448);
    }
}

namespace detail {
// f(FastScheme<M, R>) with the scheme for a kernel of K taps
template <int M_, int R_> struct FastScheme {
    static constexpr int M = M_, R = R_;
};
template <class F> inline void with_fast_scheme(int K, F&& f) {
    if (K <= 3)
        f(FastScheme<6, 3>{});
    else if (K == 7)
        f(FastScheme<5, 7>{});
    else
        f(FastScheme<6, 6>{});
}

// The products of FastWeights. A function template, since MSVC takes no constants of a generic lambda as template
// arguments in a lambda within it.
template <int M, int R>
void transform_weights(const ggml_tensor* w, int dilation, int n_threads, std::vector<PackedConv1d>& products) {
    constexpr int N = M + R - 1;
    const Isa isa = conv_isa();
    const int K = (int)w->ne[0], C_in = (int)w->ne[1], C_out = (int)w->ne[2], group = fast_group(isa);
    const int groups = (C_out + group - 1) / group, width = isa_width(resolve_isa(isa, group));
    products.resize((size_t)groups * N);
    core_parallel::for_each_chunk_work(groups, n_threads, (uint64_t)K * C_in * group, 1 << 14, [&](int begin, int end) {
        std::vector<float> scratch(fast_weights_scratch(K, R, C_in, width));
        for (int g = begin; g < end; g++) {
            const int n = std::min(group, C_out - g * group);
            for (int p = 0; p < N; p++) {
                PackedConv1d& c = products[(size_t)g * N + p];
                c.shape(nullptr, (K + R - 1) / R, C_in, (n + width - 1) / width * width, dilation, 0, isa);
                c.output_stride = group;
                c.use_fused();
            }
            transform_group<M, R>(isa, w, g * group, n, &products[(size_t)g * N], scratch.data());
        }
    });
}
} // namespace detail

// Transformed weights to keep, 1.6 to 2.7 times as large as the plain ones in F32.
struct FastWeights {
    std::vector<PackedConv1d> products; // [group of output channels][point]

    // w: ne = (K, C_in, C_out) in F16 or F32
    FastWeights(const ggml_tensor* w, int dilation, int n_threads) {
        detail::with_fast_scheme((int)w->ne[0], [&](auto scheme) {
            detail::transform_weights<decltype(scheme)::M, decltype(scheme)::R>(w, dilation, n_threads, products);
        });
    }
};

// Conv1d with stride 1 of x [T][C_in] by w, ne = (K, C_in, C_out) in F16 or F32, and `left` zeros in front: as many
// frames out as in, y [T][C_out]. Part `ith` of `nth`. Any kernel up to 12 taps. `kept`: of the same w and dilation;
// without it the weights are transformed in every call. The bits are the same.
inline void conv1d_fast(const float* x, int T, const ggml_tensor* w, const float* bias, int left, int dilation,
                        float* y, int ith, int nth, const FastWeights* kept = nullptr) {
    detail::with_fast_scheme((int)w->ne[0], [&](auto scheme) {
        detail::run_fast<decltype(scheme)::M, decltype(scheme)::R>(x, T, w, kept ? kept->products.data() : nullptr,
                                                                   bias, left, dilation, y, ith, nth);
    });
}

} // namespace core_cpu_conv1d

#undef CRISPASR_CPU_FAST_CONV1D_X86
#undef CRISPASR_CPU_FAST_CONV1D_INLINE
