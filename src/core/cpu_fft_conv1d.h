// core/cpu_fft_conv1d.h: Conv1d with long kernels over short inputs, as products of spectra.
//
// The direct sum needs kernel * outputs products for each pair of channels, this one about four per frequency: with 64 taps
// and 128 outputs a 25th. For kernels of a few taps the tiles of cpu_packed_conv1d.h are faster.
//
// Every transform runs over the rows of an array, for many columns at once. Two real columns are the real and the imaginary
// part of one complex transform. The products of one frequency are a matrix product, for which there are the tiles again.
// Rounding errors are relative to the largest value of the output, about 1e-6.

#pragma once

#include "core/cpu_packed_conv1d.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace core_cpu_fft_conv1d {

namespace detail {

constexpr int B = 16;           // complex columns per block
constexpr int kColumns = 2 * B; // real columns per block

#if defined(__GNUC__) || defined(__clang__)
#define CRISPASR_FFT_CONV_INLINE inline __attribute__((always_inline))
#define CRISPASR_FFT_CONV_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define CRISPASR_FFT_CONV_INLINE __forceinline
#define CRISPASR_FFT_CONV_RESTRICT __restrict
#else
#define CRISPASR_FFT_CONV_INLINE inline
#define CRISPASR_FFT_CONV_RESTRICT
#endif

// A complex transform (Stockham, forward sign) of n rows; a row is B real parts, then B imaginary parts.
struct Plan {
    struct Stage {
        int radix, m, stride;        // m butterflies of `stride` rows each
        std::vector<float> twiddles; // [m][radix - 1][2]
    };
    int n = 0;
    std::vector<Stage> stages;

    explicit Plan(int size = 0) : n(size) {
        int rest = size, stride = 1;
        for (int radix : {4, 2, 3, 5})
            for (; rest > 1 && rest % radix == 0; stride *= radix) {
                Stage stage{radix, rest / radix, stride, {}};
                for (int p = 0; p < stage.m; p++)
                    for (int k = 1; k < radix; k++) {
                        const double angle = -2.0 * 3.14159265358979323846 * ((int64_t)p * k % rest) / rest;
                        stage.twiddles.push_back((float)std::cos(angle));
                        stage.twiddles.push_back((float)std::sin(angle));
                    }
                rest = stage.m;
                stages.push_back(std::move(stage));
            }
    }
};

// The next size from n on that Plan can do.
inline int good_size(int n) {
    for (;; n++) {
        int rest = n;
        for (int radix : {2, 3, 5})
            while (rest % radix == 0)
                rest /= radix;
        if (rest == 1)
            return n;
    }
}

// The vectors of the transform: the arithmetic operators of these types are all it needs.
#if defined(__GNUC__) || defined(__clang__)
typedef float Lanes4 __attribute__((vector_size(16)));
typedef float Lanes8 __attribute__((vector_size(32)));
typedef float Lanes16 __attribute__((vector_size(64)));
#else
typedef float Lanes4;
#endif

template <class V> CRISPASR_FFT_CONV_INLINE void load(V& v, const float* from) {
    std::memcpy(&v, from, sizeof(V));
}

template <int R, class V> CRISPASR_FFT_CONV_INLINE void run_stage(const Plan::Stage& stage, const float* x, float* y) {
    constexpr int row = 2 * B, width = sizeof(V) / sizeof(float);
    const int m = stage.m, s = stage.stride;
    // cos and sin of 2 pi j k / R, for the odd radices
    float cosine[R][R] = {}, sine[R][R] = {};
    if (R % 2)
        for (int k = 0; k < R; k++)
            for (int j = 0; j < R; j++) {
                const double angle = 2.0 * 3.14159265358979323846 * (j * k % R) / R;
                cosine[k][j] = (float)std::cos(angle), sine[k][j] = (float)std::sin(angle);
            }
    const size_t from = (size_t)s * m * row, to = (size_t)s * row;
    for (int p = 0; p < m; p++) {
        const float* w = stage.twiddles.data() + (size_t)p * (R - 1) * 2;
        for (int q = 0; q < s; q++)
            for (int b = 0; b < B; b += width) {
                const float* in = x + (size_t)(q + s * p) * row + b;
                float* out = y + (size_t)(q + s * R * p) * row + b;
                V re[R], im[R], r[R], i[R];
                for (int j = 0; j < R; j++) {
                    load(re[j], in + j * from);
                    load(im[j], in + j * from + B);
                }
                if (R == 2) {
                    r[0] = re[0] + re[1], i[0] = im[0] + im[1];
                    r[1] = re[0] - re[1], i[1] = im[0] - im[1];
                } else if (R == 4) {
                    const V ar = re[0] + re[2 % R], ai = im[0] + im[2 % R], br = re[0] - re[2 % R],
                            bi = im[0] - im[2 % R];
                    const V cr = re[1] + re[3 % R], ci = im[1] + im[3 % R], dr = re[1] - re[3 % R],
                            di = im[1] - im[3 % R];
                    r[0] = ar + cr, i[0] = ai + ci;
                    r[1] = br + di, i[1] = bi - dr;
                    r[2 % R] = ar - cr, i[2 % R] = ai - ci;
                    r[3 % R] = br - di, i[3 % R] = bi + dr;
                } else {
                    V sum_re[R], sum_im[R], diff_re[R], diff_im[R];
                    r[0] = re[0], i[0] = im[0];
                    for (int j = 1; j <= R / 2; j++) {
                        sum_re[j] = re[j] + re[R - j], sum_im[j] = im[j] + im[R - j];
                        diff_re[j] = re[j] - re[R - j], diff_im[j] = im[j] - im[R - j];
                        r[0] = r[0] + sum_re[j], i[0] = i[0] + sum_im[j];
                    }
                    for (int k = 1; k <= R / 2; k++) {
                        V even_re = re[0], even_im = im[0];
                        V odd_re = sine[k][1] * diff_im[1], odd_im = sine[k][1] * diff_re[1];
                        even_re = even_re + cosine[k][1] * sum_re[1], even_im = even_im + cosine[k][1] * sum_im[1];
                        for (int j = 2; j <= R / 2; j++) {
                            even_re = even_re + cosine[k][j] * sum_re[j], even_im = even_im + cosine[k][j] * sum_im[j];
                            odd_re = odd_re + sine[k][j] * diff_im[j], odd_im = odd_im + sine[k][j] * diff_re[j];
                        }
                        r[k] = even_re + odd_re, i[k] = even_im - odd_im;
                        r[R - k] = even_re - odd_re, i[R - k] = even_im + odd_im;
                    }
                }
                std::memcpy(out, &r[0], sizeof(V));
                std::memcpy(out + B, &i[0], sizeof(V));
                for (int k = 1; k < R; k++) {
                    const float wr = w[2 * k - 2], wi = w[2 * k - 1];
                    const V a = r[k] * wr - i[k] * wi, c = r[k] * wi + i[k] * wr;
                    std::memcpy(out + k * to, &a, sizeof(V));
                    std::memcpy(out + k * to + B, &c, sizeof(V));
                }
            }
    }
}

// Transforms x; the result is in x or y, and is returned.
template <class V> CRISPASR_FFT_CONV_INLINE float* transform_any(const Plan& plan, float* x, float* y) {
    for (const Plan::Stage& stage : plan.stages) {
        switch (stage.radix) {
        case 2:
            run_stage<2, V>(stage, x, y);
            break;
        case 3:
            run_stage<3, V>(stage, x, y);
            break;
        case 4:
            run_stage<4, V>(stage, x, y);
            break;
        default:
            run_stage<5, V>(stage, x, y);
        }
        std::swap(x, y);
    }
    return x;
}

// The spectrum of real columns at the frequency f, times two: re and im [kColumns], from the transform z of n rows.
CRISPASR_FFT_CONV_INLINE void split(const float* z, int n, int f, float* CRISPASR_FFT_CONV_RESTRICT re,
                                    float* CRISPASR_FFT_CONV_RESTRICT im) {
    const float *a = z + (size_t)f * 2 * B, *b = z + (size_t)((n - f) % n) * 2 * B;
    for (int i = 0; i < B; i++) {
        re[i] = a[i] + b[i], im[i] = a[B + i] - b[B + i];
        re[B + i] = a[B + i] + b[B + i], im[B + i] = b[i] - a[i];
    }
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
// The same, compiled for the CPU that is found at run time.
__attribute__((target("avx2,fma"))) inline float* transform_avx2(const Plan& plan, float* x, float* y) {
    return transform_any<Lanes8>(plan, x, y);
}
__attribute__((target("avx512f"))) inline float* transform_avx512(const Plan& plan, float* x, float* y) {
    return transform_any<Lanes16>(plan, x, y);
}
#endif

inline float* transform(core_cpu_conv1d::Isa isa, const Plan& plan, float* x, float* y) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    if (isa == core_cpu_conv1d::Isa::avx512f)
        return transform_avx512(plan, x, y);
    if (isa == core_cpu_conv1d::Isa::avx2)
        return transform_avx2(plan, x, y);
#endif
    (void)isa;
    return transform_any<Lanes4>(plan, x, y);
}

} // namespace detail

// A convolution for inputs of one length. y[t] = sum over k of w[k] x[t * stride + k - pad_left], zeros outside of x.
class FftConv1d {
public:
    // Memory for run(), which the convolutions of a model can share.
    struct Work {
        std::vector<float> in, out;
    };

    int C_in = 0, C_out = 0, T_in = 0, T_out = 0;

    // Weights [C_out][C_in][K]. False without tiles for this many output channels or a CPU that has them.
    bool pack(const float* w, int K, int in, int out, int stride_, int pad_left, int frames_in, int frames_out,
              int threads) {
        using namespace detail;
        const core_cpu_conv1d::Isa isa = core_cpu_conv1d::resolve_isa(core_cpu_conv1d::best_isa(), 2 * out);
        if (isa == core_cpu_conv1d::Isa::scalar || K < 1 || stride_ < 1 || frames_in < 1 || frames_out < 1)
            return false;
        C_in = in, C_out = out, T_in = frames_in, T_out = frames_out, stride = stride_;
        // The taps that meet the input at all, and a size for which nothing wraps around into the wrong place.
        const int first = std::max(0, pad_left - (T_out - 1) * stride), last = std::min(K, pad_left + T_in);
        if (first >= last)
            return false;
        const int lowest = first - pad_left, highest = (T_out - 1) * stride + last - 1 - pad_left;
        const int needed = std::max({T_in, T_in - lowest, highest + 1});
        const int M = std::max(good_size((needed + stride - 1) / stride), good_size(T_out)), N = M * stride;
        if (good_size(N) != N)
            return false; // a stride with other factors
        forward = Plan(N);
        inverse = Plan(M);
        bins.assign((size_t)M / 2 + 1, core_cpu_conv1d::PackedConv1d());
        for (core_cpu_conv1d::PackedConv1d& bin : bins) {
            if (!bin.shape(nullptr, 1, stride * C_in, 2 * C_out, 1, 0, isa))
                return false;
            bin.use_fused();
        }
        const int width = bins[0].width;
        const float scale = 0.25f / N; // split() doubles, here and in run()
        core_parallel::for_each_chunk(C_out, threads, [&](int begin, int end) {
            std::vector<float> z((size_t)N * kColumns), other(z.size());
            float re[kColumns], im[kColumns];
            for (int o = begin; o < end; o++)
                for (int i0 = 0; i0 < C_in; i0 += kColumns) {
                    const int n = std::min(kColumns, C_in - i0);
                    std::fill(z.begin(), z.end(), 0.0f);
                    for (int i = 0; i < n; i++)
                        for (int k = first; k < last; k++)
                            z[(size_t)((k - pad_left + N) % N) * kColumns + i] = w[((size_t)o * C_in + i0 + i) * K + k];
                    const float* spectrum = transform(isa, forward, z.data(), other.data());
                    // The sum is a correlation: the conjugate of the spectrum, (re, -im).
                    for (int k = 0; k <= M / 2; k++)
                        for (int m = 0; m < stride; m++) {
                            split(spectrum, N, k + m * M, re, im);
                            for (int half = 0; half < 2; half++) {
                                const int channel = half * C_out + o;
                                float* to = bins[k].weights.data() + (size_t)(channel / width) * width * stride * C_in +
                                            channel % width;
                                for (int i = 0; i < n; i++)
                                    to[(size_t)(m * C_in + i0 + i) * width] = half ? -im[i] * scale : re[i] * scale;
                            }
                        }
                }
        });
        return true;
    }

    bool valid() const { return !bins.empty(); }

    // n sequences at once. Their channels are the columns, sequence * C + channel, in blocks of kColumns, the last one
    // filled up with zeros or other values that are not much larger: x [blocks(n, C_in)][T_in][kColumns] to y [blocks(n, C_out)][T_out][kColumns]. Rows of all
    // columns would lie a power of two apart and drive each other out of the cache.
    static constexpr int kColumns = detail::kColumns;
    static int blocks(int n, int C) { return (n * C + kColumns - 1) / kColumns; }

    void run(const float* x, int n, float* y, Work& work, int threads) const {
        using namespace detail;
        const core_cpu_conv1d::Isa isa = bins[0].isa;
        const int N = forward.n, M = inverse.n, n_bins = M / 2 + 1;
        const int blocks_in = blocks(n, C_in), blocks_out = blocks(n, C_out);
        // Spectra of the input, [block][bin][stride][re, im][kColumns], and of the output, [block][bin][re, im][kColumns]
        const size_t part_in = (size_t)stride * 2 * kColumns, part_out = 2 * kColumns;
        if (work.in.size() < blocks_in * n_bins * part_in)
            work.in.resize(blocks_in * n_bins * part_in);
        if (work.out.size() < blocks_out * n_bins * part_out)
            work.out.resize(blocks_out * n_bins * part_out);
        float *const X = work.in.data(), *const Y = work.out.data();
        if (n * C_out % kColumns)
            std::fill_n(Y + (blocks_out - 1) * n_bins * part_out, n_bins * part_out, 0.0f);

        core_parallel::for_each_chunk(blocks_in, threads, [&](int begin, int end) {
            std::vector<float> z((size_t)N * kColumns), other(z.size());
            for (int block = begin; block < end; block++) {
                const size_t given = (size_t)T_in * kColumns;
                std::memcpy(z.data(), x + block * given, given * sizeof(float));
                std::fill(z.begin() + given, z.end(), 0.0f);
                const float* spectrum = transform(isa, forward, z.data(), other.data());
                float* to = X + block * n_bins * part_in;
                for (int k = 0; k < n_bins; k++)
                    for (int m = 0; m < stride; m++, to += 2 * kColumns)
                        split(spectrum, N, k + m * M, to, to + kColumns);
            }
        });

        core_parallel::for_each_chunk(n_bins, threads, [&](int begin, int end) {
            const size_t half = (size_t)n * C_in * stride, out = (size_t)n * C_out;
            std::vector<float> row(2 * half), products(4 * out); // [re, im of x][n][re, im of w][C_out]
            for (int k = begin; k < end; k++) {
                for (int block = 0; block < blocks_in; block++) {
                    const float* from = X + (block * n_bins + (size_t)k) * part_in;
                    const size_t column = (size_t)block * kColumns;
                    const int count = (int)std::min<size_t>(kColumns, (size_t)n * C_in - column);
                    for (int m = 0; m < stride; m++, from += 2 * kColumns)
                        for (int i = 0; i < count;) { // the part of the block that belongs to one sequence
                            const size_t c = column + i, channel = c % C_in;
                            const int length = (int)std::min<size_t>(count - i, C_in - channel);
                            float* to = row.data() + (c / C_in * stride + m) * C_in + channel;
                            std::memcpy(to, from + i, length * sizeof(float));
                            std::memcpy(to + half, from + kColumns + i, length * sizeof(float));
                            i += length;
                        }
                }
                bins[k].run_rows(row.data(), products.data(), 2 * n, 0, 2 * n);
                for (int i = 0; i < n; i++) {
                    const float *a = products.data() + (size_t)i * 2 * C_out, *b = a + 2 * out;
                    for (int c = 0; c < C_out;) {
                        const size_t column = (size_t)i * C_out + c, at = column % kColumns;
                        const int length = (int)std::min<size_t>(C_out - c, kColumns - at);
                        float* to = Y + (column / kColumns * n_bins + k) * part_out + at;
                        for (int l = 0; l < length; l++) {
                            to[l] = a[c + l] - b[C_out + c + l];
                            to[kColumns + l] = a[C_out + c + l] + b[c + l];
                        }
                        c += length;
                    }
                }
            }
        });

        core_parallel::for_each_chunk(blocks_out, threads, [&](int begin, int end) {
            std::vector<float> z((size_t)M * kColumns), other(z.size());
            for (int block = begin; block < end; block++) {
                // The inverse transform is the forward one with the real and the imaginary parts exchanged.
                for (int k = 0; k < n_bins; k++) {
                    const float *re = Y + (block * (size_t)n_bins + k) * part_out, *im = re + kColumns;
                    float *one = z.data() + (size_t)k * kColumns, *two = z.data() + (size_t)((M - k) % M) * kColumns;
                    for (int i = 0; i < B; i++) {
                        two[i] = re[B + i] - im[i], two[B + i] = re[i] + im[B + i];
                        one[i] = re[B + i] + im[i], one[B + i] = re[i] - im[B + i];
                    }
                }
                const float* from = transform(isa, inverse, z.data(), other.data());
                float* to = y + (size_t)block * T_out * kColumns;
                for (int t = 0; t < T_out; t++, from += kColumns, to += kColumns) {
                    std::memcpy(to, from + B, B * sizeof(float));
                    std::memcpy(to + B, from, B * sizeof(float));
                }
            }
        });
    }

private:
    int stride = 1;
    detail::Plan forward, inverse;
    std::vector<core_cpu_conv1d::PackedConv1d> bins; // one per frequency: (stride * C_in) -> (2 * C_out)
};

#undef CRISPASR_FFT_CONV_INLINE
#undef CRISPASR_FFT_CONV_RESTRICT

} // namespace core_cpu_fft_conv1d
