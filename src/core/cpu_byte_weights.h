// core/cpu_byte_weights.h — matrix products with weights of 8 bits and activations in F32.
//
// The time of a large F16 matrix times one or two vectors is the time to read it from main memory. A copy with 8 bits
// per value and a scale per 32 values, as in Q8_0, is half as long. ggml's kernels for Q8_0 also round the activations
// to 8 bits, which costs as much precision again; here they stay as they are. For a model that was trained and published
// in bfloat16 (8 bits of mantissa) the rounding of the weights is no larger than that of the original's own arithmetic.
//
// A ggml custom op, so only for graphs that run on the CPU backend. AVX-512 or AVX2 with FMA; elsewhere supported() is
// false and callers keep ggml_mul_mat.
#pragma once

#include "core/parallel_for.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#define CRISPASR_CPU_BYTE_WEIGHTS_X86 1
#include <immintrin.h>
#else
#define CRISPASR_CPU_BYTE_WEIGHTS_X86 0
#endif

namespace core_cpu_byte_weights {

enum class Isa { none, avx2, avx512 };

inline Isa best_isa() {
#if CRISPASR_CPU_BYTE_WEIGHTS_X86
    static const Isa isa = [] {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f"))
            return Isa::avx512;
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? Isa::avx2 : Isa::none;
    }();
    return isa;
#else
    return Isa::none;
#endif
}

constexpr int kRows = 16; // rows of the matrix that are stored together
constexpr int kCols = 32; // values of a row that share a scale

// 16 rows of 32 values: the scales, then the values column by column.
struct alignas(64) Block {
    float scale[kRows];
    int8_t q[kCols * kRows];
};

namespace detail {

// out[r][c] = sum over k of row r * x[c], for 16 rows and `cols` vectors of 32 * n_blocks values.
using Kernel = void (*)(const Block* w, int64_t n_blocks, const float* x, int64_t x_stride, int cols, float* out);

inline void kernel_plain(const Block* w, int64_t n_blocks, const float* x, int64_t x_stride, int cols, float* out) {
    for (int c = 0; c < cols; c++) {
        float sum[kRows] = {};
        for (int64_t b = 0; b < n_blocks; b++)
            for (int r = 0; r < kRows; r++) {
                float s = 0.0f;
                for (int k = 0; k < kCols; k++)
                    s += (float)w[b].q[k * kRows + r] * x[c * x_stride + b * kCols + k];
                sum[r] += s * w[b].scale[r];
            }
        std::memcpy(out + c * kRows, sum, sizeof(sum));
    }
}

// 16 rows of 32 values, `stride` apart, rounded to the nearest of 127 steps on either side of zero.
inline void pack_plain(const float* x, int64_t stride, Block& to) {
    for (int r = 0; r < kRows; r++, x += stride) {
        float largest = 0.0f;
        for (int k = 0; k < kCols; k++)
            largest = std::max(largest, std::fabs(x[k]));
        const float inverse = largest > 0.0f ? 127.0f / largest : 0.0f;
        to.scale[r] = largest / 127.0f;
        for (int k = 0; k < kCols; k++)
            to.q[k * kRows + r] = (int8_t)std::nearbyint(x[k] * inverse);
    }
}

#if CRISPASR_CPU_BYTE_WEIGHTS_X86
__attribute__((target("avx2,fma"))) inline void pack_simd(const float* x, int64_t stride, Block& to) {
    __m128i half[2][kRows]; // values 0-15 and 16-31 of every row
    const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int r = 0; r < kRows; r++, x += stride) {
        __m256 most = _mm256_setzero_ps();
        for (int k = 0; k < kCols; k += 8)
            most = _mm256_max_ps(most, _mm256_and_ps(_mm256_loadu_ps(x + k), magnitude));
        alignas(32) float m[8];
        _mm256_store_ps(m, most);
        const float largest = *std::max_element(m, m + 8);
        to.scale[r] = largest / 127.0f;
        const __m256 inverse = _mm256_set1_ps(largest > 0.0f ? 127.0f / largest : 0.0f);
        for (int h = 0; h < 2; h++) {
            const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + h * 16), inverse));
            const __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + h * 16 + 8), inverse));
            const __m256i words = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xd8);
            half[h][r] = _mm_packs_epi16(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1));
        }
    }
    for (int h = 0; h < 2; h++) {
        // Interleaving the first half of 16 rows with the second one four times transposes them.
        __m128i a[kRows], b[kRows];
        std::memcpy(a, half[h], sizeof(a));
        for (int round = 0; round < 4; round++) {
            for (int i = 0; i < kRows / 2; i++) {
                b[2 * i] = _mm_unpacklo_epi8(a[i], a[i + kRows / 2]);
                b[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + kRows / 2]);
            }
            std::memcpy(a, b, sizeof(a));
        }
        std::memcpy(to.q + h * 16 * kRows, a, sizeof(a));
    }
}

constexpr int kMaxCols = 4;

// The hardware stops at the end of a page of 4 KB, seven blocks. Asking for the blocks ahead made the product with two
// vectors a third faster on a Xeon with AVX-512 (weights in main memory, four threads).
constexpr int kAhead = 4;
inline void prefetch(const Block* w) {
    for (std::size_t i = 0; i < sizeof(Block); i += 64)
        _mm_prefetch((const char*)w + i, _MM_HINT_T0);
}

template <int COLS>
__attribute__((target("avx512f"))) inline void kernel_avx512_n(const Block* w, int64_t n_blocks, const float* x,
                                                               int64_t x_stride, float* out) {
    __m512 sum[COLS];
    for (int c = 0; c < COLS; c++)
        sum[c] = _mm512_setzero_ps();
    for (int64_t b = 0; b < n_blocks; b++, x += kCols) {
        __m512 even[COLS], odd[COLS]; // two sums, for the latency of the multiply-add
        for (int c = 0; c < COLS; c++)
            even[c] = odd[c] = _mm512_setzero_ps();
        prefetch(w + b + kAhead);
        const int8_t* q = w[b].q;
        for (int k = 0; k < kCols; k += 2, q += 2 * kRows) {
            const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i*)q)));
            const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i*)(q + kRows))));
            for (int c = 0; c < COLS; c++) {
                even[c] = _mm512_fmadd_ps(w0, _mm512_set1_ps(x[c * x_stride + k]), even[c]);
                odd[c] = _mm512_fmadd_ps(w1, _mm512_set1_ps(x[c * x_stride + k + 1]), odd[c]);
            }
        }
        const __m512 scale = _mm512_load_ps(w[b].scale);
        for (int c = 0; c < COLS; c++)
            sum[c] = _mm512_fmadd_ps(_mm512_add_ps(even[c], odd[c]), scale, sum[c]);
    }
    for (int c = 0; c < COLS; c++)
        _mm512_storeu_ps(out + c * kRows, sum[c]);
}

template <int COLS>
__attribute__((target("avx2,fma"))) inline void kernel_avx2_n(const Block* w, int64_t n_blocks, const float* x,
                                                              int64_t x_stride, float* out) {
    __m256 sum[COLS][2];
    for (int c = 0; c < COLS; c++)
        sum[c][0] = sum[c][1] = _mm256_setzero_ps();
    for (int64_t b = 0; b < n_blocks; b++, x += kCols) {
        __m256 part[COLS][2];
        for (int c = 0; c < COLS; c++)
            part[c][0] = part[c][1] = _mm256_setzero_ps();
        prefetch(w + b + kAhead);
        const int8_t* q = w[b].q;
        for (int k = 0; k < kCols; k++, q += kRows) {
            const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)q)));
            const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + 8))));
            for (int c = 0; c < COLS; c++) {
                const __m256 v = _mm256_set1_ps(x[c * x_stride + k]);
                part[c][0] = _mm256_fmadd_ps(w0, v, part[c][0]);
                part[c][1] = _mm256_fmadd_ps(w1, v, part[c][1]);
            }
        }
        for (int c = 0; c < COLS; c++) {
            sum[c][0] = _mm256_fmadd_ps(part[c][0], _mm256_load_ps(w[b].scale), sum[c][0]);
            sum[c][1] = _mm256_fmadd_ps(part[c][1], _mm256_load_ps(w[b].scale + 8), sum[c][1]);
        }
    }
    for (int c = 0; c < COLS; c++) {
        _mm256_storeu_ps(out + c * kRows, sum[c][0]);
        _mm256_storeu_ps(out + c * kRows + 8, sum[c][1]);
    }
}

inline void kernel_avx512(const Block* w, int64_t n, const float* x, int64_t s, int cols, float* out) {
    static constexpr decltype(&kernel_avx512_n<1>) f[kMaxCols] = {kernel_avx512_n<1>, kernel_avx512_n<2>,
                                                                  kernel_avx512_n<3>, kernel_avx512_n<4>};
    for (int c = 0; c < cols; c += kMaxCols)
        f[std::min(kMaxCols, cols - c) - 1](w, n, x + c * s, s, out + c * kRows);
}

inline void kernel_avx2(const Block* w, int64_t n, const float* x, int64_t s, int cols, float* out) {
    static constexpr decltype(&kernel_avx2_n<1>) f[kMaxCols] = {kernel_avx2_n<1>, kernel_avx2_n<2>, kernel_avx2_n<3>,
                                                                kernel_avx2_n<4>};
    for (int c = 0; c < cols; c += kMaxCols)
        f[std::min(kMaxCols, cols - c) - 1](w, n, x + c * s, s, out + c * kRows);
}
#else
constexpr auto pack_simd = pack_plain;
#endif

inline Kernel kernel(Isa isa) {
#if CRISPASR_CPU_BYTE_WEIGHTS_X86
    if (isa == Isa::avx512)
        return kernel_avx512;
    if (isa == Isa::avx2)
        return kernel_avx2;
#endif
    (void)isa;
    return kernel_plain;
}

} // namespace detail

// The packed copy of one matrix. Must outlive the graphs that use it.
class Matrix {
public:
    // Whether w, a matrix of ggml's shape (inputs, outputs) in main memory, can be packed for this CPU.
    static bool supported(const ggml_tensor* w) {
        return best_isa() != Isa::none && w && w->data && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
               (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) && w->ne[0] % kCols == 0;
    }

    void pack(const ggml_tensor* w, int n_threads, Isa isa = best_isa()) {
        inputs = w->ne[0];
        outputs = w->ne[1];
        kernel_ = detail::kernel(isa);
        const int64_t n_blocks = inputs / kCols, n_panels = (outputs + kRows - 1) / kRows;
        blocks_.reset(new Block[(size_t)(n_blocks * n_panels)]);
        core_parallel::for_each_chunk((int)n_panels, n_threads, [&](int first, int last) {
            std::vector<float> rows((size_t)(inputs * kRows));
            for (int p = first; p < last; p++) {
                const int64_t begin = p * (int64_t)kRows * inputs,
                              count = std::min(outputs * inputs - begin, inputs * kRows);
                if (w->type == GGML_TYPE_F16)
                    ggml_fp16_to_fp32_row((const ggml_fp16_t*)w->data + begin, rows.data(), count);
                else
                    std::memcpy(rows.data(), (const float*)w->data + begin, (size_t)count * sizeof(float));
                std::fill(rows.begin() + count, rows.end(), 0.0f);
                for (int64_t b = 0; b < n_blocks; b++)
                    (isa == Isa::none ? detail::pack_plain : detail::pack_simd)(rows.data() + b * kCols, inputs,
                                                                                blocks_[(size_t)(p * n_blocks + b)]);
            }
        });
    }

    // The rows [first, last) * 16 of the product with `cols` vectors; y[c * outputs + row].
    void run(const float* x, float* y, int64_t cols, int64_t first, int64_t last) const {
        const int64_t n_blocks = inputs / kCols;
        constexpr int64_t step = 32;
        float out[step * kRows];
        for (int64_t p = first; p < last; p++) {
            const int64_t rows = std::min<int64_t>(kRows, outputs - p * kRows);
            for (int64_t c = 0; c < cols; c += step) {
                const int n = (int)std::min(step, cols - c);
                kernel_(&blocks_[(size_t)(p * n_blocks)], n_blocks, x + c * inputs, inputs, n, out);
                for (int i = 0; i < n; i++)
                    std::memcpy(y + (c + i) * outputs + p * kRows, out + i * kRows, (size_t)rows * sizeof(float));
            }
        }
    }

    int64_t panels() const { return (outputs + kRows - 1) / kRows; }

    int64_t inputs = 0, outputs = 0;

private:
    std::unique_ptr<Block[]> blocks_;
    detail::Kernel kernel_ = nullptr;
};

namespace detail {
inline void mul_mat_op(ggml_tensor* dst, int ith, int nth, void* matrix) {
    const auto* w = static_cast<const Matrix*>(matrix);
    const ggml_tensor* x = dst->src[0];
    const int64_t n = w->panels();
    w->run((const float*)x->data, (float*)dst->data, ggml_nrows(x), n * ith / nth, n * (ith + 1) / nth);
}
} // namespace detail

// ggml_mul_mat(ctx, w, x) for the packed w and x F32.
inline ggml_tensor* mul_mat(ggml_context* ctx, const Matrix& w, ggml_tensor* x) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == w.inputs && ggml_is_contiguous(x));
    ggml_tensor* args[] = {x};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, w.outputs, x->ne[1], x->ne[2], x->ne[3], args, 1, detail::mul_mat_op,
                          GGML_N_TASKS_MAX, const_cast<Matrix*>(&w));
}

// The packed matrices of a model. add() them once after loading, then apply() to every graph after it is built.
class Weights {
public:
    // CRISPASR_BYTE_WEIGHTS=0 keeps the matrices as they are in the file.
    static bool enabled() {
        static const bool on = [] {
            const char* e = std::getenv("CRISPASR_BYTE_WEIGHTS");
            return !(e && *e == '0') && best_isa() != Isa::none;
        }();
        return on;
    }

    // Packs w if it is an F16 matrix of a shape that Matrix takes. An F32 file is one somebody chose for its precision.
    void add(const ggml_tensor* w, int n_threads) {
        if (!enabled() || !Matrix::supported(w) || w->type != GGML_TYPE_F16 || matrices_.count(w))
            return;
        std::unique_ptr<Matrix> m(new Matrix);
        m->pack(w, n_threads);
        matrices_.emplace(w, std::move(m));
    }

    std::size_t size() const { return matrices_.size(); }
    bool has(const ggml_tensor* w) const { return matrices_.count(w) != 0; }

    // Products with more vectors than this keep ggml's kernels: there the arithmetic takes the time, not the memory.
    static constexpr int64_t kMostVectors = 8;

    // Replaces the products of the graph with an added matrix on the left. Before the graph is allocated.
    void apply(ggml_cgraph* gf) const {
        if (matrices_.empty() || !gf)
            return;
        alignas(16) char buffer[2048] = {};
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor* node = ggml_graph_node(gf, i);
            if (node->op != GGML_OP_MUL_MAT)
                continue;
            const auto found = matrices_.find(node->src[0]);
            ggml_tensor* x = node->src[1];
            if (found == matrices_.end() || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
                ggml_nrows(x) > kMostVectors)
                continue;
            // The operation and its parameters come from a node made the usual way; name, shape and users stay.
            ggml_context* ctx = ggml_init({sizeof(buffer), buffer, true});
            const ggml_tensor* made = mul_mat(ctx, *found->second, x);
            node->op = made->op;
            std::memcpy(node->op_params, made->op_params, sizeof(node->op_params));
            for (int s = 0; s < GGML_MAX_SRC; s++)
                node->src[s] = made->src[s];
            ggml_free(ctx);
        }
    }

private:
    std::unordered_map<const ggml_tensor*, std::unique_ptr<Matrix>> matrices_;
};

} // namespace core_cpu_byte_weights
