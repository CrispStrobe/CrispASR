#pragma once

#include "core/parallel_for.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <type_traits>
#include <memory>
#include <utility>
#include <new>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CRISPASR_CPU_PACKED_CONV1D_X86 1
#else
#define CRISPASR_CPU_PACKED_CONV1D_X86 0
#endif

#if defined(__aarch64__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define CRISPASR_CPU_PACKED_CONV1D_NEON 1
#else
#define CRISPASR_CPU_PACKED_CONV1D_NEON 0
#endif

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define CRISPASR_CPU_PACKED_CONV1D_WASM 1
#else
#define CRISPASR_CPU_PACKED_CONV1D_WASM 0
#endif

namespace core_cpu_conv1d {

enum class Isa {
    scalar,
    neon,
    avx2,
    avx512f,
    wasm, // convolutions only, see conv_isa()
};

inline const char* isa_name(Isa isa) {
    switch (isa) {
    case Isa::neon:
        return "neon";
    case Isa::avx2:
        return "avx2";
    case Isa::avx512f:
        return "avx512f";
    case Isa::wasm:
        return "wasm";
    default:
        return "scalar";
    }
}

inline int isa_width(Isa isa) {
    switch (isa) {
    case Isa::neon:
    case Isa::wasm:
        return 4;
    case Isa::avx2:
        return 8;
    case Isa::avx512f:
        return 16;
    default:
        return 1;
    }
}

inline bool isa_available(Isa isa) {
    if (isa == Isa::scalar)
        return true;
#if CRISPASR_CPU_PACKED_CONV1D_NEON
    if (isa == Isa::neon)
        return true;
#endif
#if CRISPASR_CPU_PACKED_CONV1D_WASM
    if (isa == Isa::wasm)
        return true;
#endif
#if CRISPASR_CPU_PACKED_CONV1D_X86
    if (isa == Isa::avx512f)
        return __builtin_cpu_supports("avx512f");
    if (isa == Isa::avx2)
        return __builtin_cpu_supports("avx2");
#endif
    return false;
}

// AVX-512F and NEON on ARM64 always have the instruction, AVX2 is a separate feature from FMA.
inline bool fused_available(Isa isa) {
#if CRISPASR_CPU_PACKED_CONV1D_X86
    return isa == Isa::avx512f || (isa == Isa::avx2 && __builtin_cpu_supports("fma"));
#elif defined(__aarch64__)
    return isa == Isa::neon;
#else
    (void)isa;
    return false;
#endif
}

inline Isa best_isa() {
    static const Isa isa = [] {
#if CRISPASR_CPU_PACKED_CONV1D_X86
        if (isa_available(Isa::avx512f))
            return Isa::avx512f;
        if (isa_available(Isa::avx2))
            return Isa::avx2;
#endif
#if CRISPASR_CPU_PACKED_CONV1D_NEON
        if (isa_available(Isa::neon))
            return Isa::neon;
#endif
        return Isa::scalar;
    }();
    return isa;
}

// The ISA for convolutions. The browser build has tiles for them, but none for the matrix products and the attention
// that go by best_isa().
inline Isa conv_isa() {
#if CRISPASR_CPU_PACKED_CONV1D_WASM
    return Isa::wasm;
#else
    return best_isa();
#endif
}

// requested is a ceiling: fall back to a narrower SIMD ISA when C_out
// is not divisible by the requested vector width.
inline Isa resolve_isa(Isa requested, int output_channels) {
#if CRISPASR_CPU_PACKED_CONV1D_X86
    if (requested == Isa::avx512f && isa_available(Isa::avx512f) && output_channels % 16 == 0)
        return Isa::avx512f;
    if ((requested == Isa::avx512f || requested == Isa::avx2) && isa_available(Isa::avx2) && output_channels % 8 == 0)
        return Isa::avx2;
#endif
#if CRISPASR_CPU_PACKED_CONV1D_NEON
    if (requested == Isa::neon && isa_available(Isa::neon) && output_channels % 4 == 0)
        return Isa::neon;
#endif
#if CRISPASR_CPU_PACKED_CONV1D_WASM
    if (requested == Isa::wasm && output_channels % 4 == 0)
        return Isa::wasm;
#endif
    return Isa::scalar;
}

// Floats that a vector leaves unset, so that the threads which fill them also touch their memory first.
template <class T> struct UnsetAllocator : std::allocator<T> {
    template <class U> struct rebind {
        using other = UnsetAllocator<U>;
    };
    UnsetAllocator() = default;
    template <class U> UnsetAllocator(const UnsetAllocator<U>&) {}
    template <class U> void construct(U* p) { ::new ((void*)p) U; }
    template <class U, class... Args> void construct(U* p, Args&&... args) {
        ::new ((void*)p) U(std::forward<Args>(args)...);
    }
};

struct Identity {
    constexpr float operator()(float value) const noexcept { return value; }
};

// F32 Conv1d with packed weights.
// Input/output layout is time-major [T][C]. Original weights are [OC][IC][K],
// matching ggml's contiguous K dimension for ne=(K, IC, OC).
struct PackedConv1d {
    int kernel = 0;
    int input_channels = 0;
    int output_channels = 0;
    int dilation = 1;
    int left_padding = 0;
    int width = 1;
    int output_stride = 0; // floats from one output frame to the next, 0: output_channels
    Isa isa = Isa::scalar;
    // Fused multiply-add: faster and rounded once less, but no longer the bits of the scalar loop. See use_fused().
    bool fused = false;
    std::vector<float, UnsetAllocator<float>> weights; // [OC_block][K][IC][lane]
    std::vector<float> bias;                           // [OC]

    std::size_t row_stride() const { return static_cast<std::size_t>(output_stride ? output_stride : output_channels); }

    // Everything but the weights, which have their size but no values yet.
    bool shape(const float* bias_oc, int kernel_size, int n_input_channels, int n_output_channels, int dilation_value,
               int left_padding_value, Isa requested = conv_isa()) {
        if (kernel_size <= 0 || n_input_channels <= 0 || n_output_channels <= 0 || dilation_value <= 0 ||
            left_padding_value < 0)
            return false;

        kernel = kernel_size;
        input_channels = n_input_channels;
        output_channels = n_output_channels;
        dilation = dilation_value;
        left_padding = left_padding_value;
        isa = resolve_isa(requested, output_channels);
        width = isa_width(isa);
        assert(output_channels % width == 0);

        weights.resize(static_cast<std::size_t>(kernel) * input_channels * output_channels);
        bias.assign(static_cast<std::size_t>(output_channels), 0.0f);
        if (bias_oc)
            std::memcpy(bias.data(), bias_oc, static_cast<std::size_t>(output_channels) * sizeof(float));
        return true;
    }

    // The weights [lane][IC][K] of the `width` output channels from `oc` on. Blocks can be packed on different threads.
    void pack_block(int oc, const float* from) {
        float* const block = weights.data() + static_cast<std::size_t>(oc) * kernel * input_channels;
        for (int ic = 0; ic < input_channels; ++ic) // the K values of one kernel lie together
            for (int lane = 0; lane < width; ++lane) {
                const float* row = from + (static_cast<std::size_t>(lane) * input_channels + ic) * kernel;
                for (int k = 0; k < kernel; ++k)
                    block[(static_cast<std::size_t>(k) * input_channels + ic) * width + lane] = row[k];
            }
    }

    // Pack [OC][IC][K] into [OC_block][K][IC][lane] once at model load.
    bool reset(const float* weights_ocick, const float* bias_oc, int kernel_size, int n_input_channels,
               int n_output_channels, int dilation_value, int left_padding_value, Isa requested = conv_isa()) {
        if (!weights_ocick || !shape(bias_oc, kernel_size, n_input_channels, n_output_channels, dilation_value,
                                     left_padding_value, requested))
            return false;
        for (int oc = 0; oc < output_channels; oc += width)
            pack_block(oc, weights_ocick + static_cast<std::size_t>(oc) * input_channels * kernel);
        return true;
    }

    // For callers that do not need the same bits on every CPU.
    void use_fused() { fused = fused_available(isa); }

    bool valid() const {
        return kernel > 0 && input_channels > 0 && output_channels > 0 && dilation > 0 && left_padding >= 0 &&
               width > 0 && output_channels % width == 0 &&
               weights.size() == static_cast<std::size_t>(kernel) * input_channels * output_channels &&
               bias.size() == static_cast<std::size_t>(output_channels);
    }

    template <class InputTransform, class OutputTransform>
    void run_rows(const float* input, float* output, int frames, int begin, int end, InputTransform input_transform,
                  OutputTransform output_transform) const;

    // Output frames [begin, end) of an input of `frames` frames. They may go on past its end, where the input counts as
    // zero: a transposed convolution needs that.
    void run_rows(const float* input, float* output, int frames, int begin, int end) const {
        run_rows(input, output, frames, begin, end, Identity{}, Identity{});
    }

    template <class OutputTransform>
    void run_rows(const float* input, float* output, int frames, int begin, int end,
                  OutputTransform output_transform) const {
        run_rows(input, output, frames, begin, end, Identity{}, output_transform);
    }

    // Only the output channels [block_begin * width, block_end * width); the others in `output` stay as they are.
    void run_blocks(const float* input, float* output, int frames, int block_begin, int block_end) const {
        run_blocks(input, output, frames, 0, frames, block_begin, block_end);
    }
    void run_blocks(const float* input, float* output, int frames, int begin, int end, int block_begin,
                    int block_end) const {
        run_rows_of_blocks(input, output, frames, begin, end, block_begin, block_end, Identity{}, Identity{});
    }

    void run(const float* input, float* output, int frames, int n_threads = 1) const {
        run(input, output, frames, n_threads, Identity{}, Identity{});
    }

    // Common case: a post-conv transform, e.g. F0 Conv1d + ELU.
    template <class OutputTransform>
    void run(const float* input, float* output, int frames, int n_threads, OutputTransform output_transform) const {
        run(input, output, frames, n_threads, Identity{}, output_transform);
    }

    template <class InputTransform, class OutputTransform>
    void run(const float* input, float* output, int frames, int n_threads, InputTransform input_transform,
             OutputTransform output_transform) const {
        core_parallel::for_each_chunk(frames, n_threads, [&](int begin, int end) {
            run_rows(input, output, frames, begin, end, input_transform, output_transform);
        });
    }

private:
    template <class InputTransform, class OutputTransform>
    void run_rows_of_blocks(const float* input, float* output, int frames, int begin, int end, int block_begin,
                            int block_end, InputTransform input_transform, OutputTransform output_transform) const;
};

namespace detail {

// Keep the K -> IC accumulation order identical across scalar/SIMD.
// Input/output transforms are scalar policies intentionally applied per value/lane.

#if defined(__clang__)
#define CRISPASR_CPU_PACKED_CONV1D_NO_CONTRACT
#define CRISPASR_CPU_PACKED_CONV1D_CLANG_NO_CONTRACT _Pragma("clang fp contract(off)")
#elif defined(__GNUC__)
#define CRISPASR_CPU_PACKED_CONV1D_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#define CRISPASR_CPU_PACKED_CONV1D_CLANG_NO_CONTRACT
#else
#define CRISPASR_CPU_PACKED_CONV1D_NO_CONTRACT
#define CRISPASR_CPU_PACKED_CONV1D_CLANG_NO_CONTRACT
#endif

template <class InputTransform, class OutputTransform>
CRISPASR_CPU_PACKED_CONV1D_NO_CONTRACT inline void run_scalar_rows(const PackedConv1d& conv, const float* input,
                                                                   float* output, int frames, int begin, int end,
                                                                   int block_begin, int block_end,
                                                                   InputTransform input_transform,
                                                                   OutputTransform output_transform) {
    CRISPASR_CPU_PACKED_CONV1D_CLANG_NO_CONTRACT
    assert(conv.width == 1);
    for (int t = begin; t < end; ++t) {
        float* out = output + static_cast<std::size_t>(t) * conv.row_stride();
        for (int oc = block_begin; oc < block_end; ++oc) {
            float sum = conv.bias[oc];
            const float* block_weights =
                conv.weights.data() + static_cast<std::size_t>(oc) * conv.kernel * conv.input_channels;
            for (int k = 0; k < conv.kernel; ++k) {
                const int src_t = t + k * conv.dilation - conv.left_padding;
                if (src_t < 0 || src_t >= frames)
                    continue;
                const float* in = input + static_cast<std::size_t>(src_t) * conv.input_channels;
                const float* wk = block_weights + static_cast<std::size_t>(k) * conv.input_channels;
                for (int ic = 0; ic < conv.input_channels; ++ic)
                    sum += wk[ic] * input_transform(in[ic]);
            }
            out[oc] = output_transform(sum);
        }
    }
}

// GCC keeps the arrays of a tile in registers only if these loops are gone early enough; -O2 needs to be told.
#if defined(__GNUC__) && !defined(__clang__)
#define CRISPASR_CPU_PACKED_CONV1D_UNROLL _Pragma("GCC unroll 8")
#else
#define CRISPASR_CPU_PACKED_CONV1D_UNROLL
#endif

// One vector register per output frame and channel block, each with its own chain: `NT` frames times `NB` blocks in
// flight hide the latency of the additions, and each weight is loaded once for all frames. Taps [k0, k1) must lie
// within the input for all frames from t on.
#if CRISPASR_CPU_PACKED_CONV1D_NEON
template <bool Fused>
CRISPASR_CPU_PACKED_CONV1D_NO_CONTRACT inline float32x4_t add_product_neon(float32x4_t sum, float32x4_t w,
                                                                           float32x4_t x) {
    CRISPASR_CPU_PACKED_CONV1D_CLANG_NO_CONTRACT
#if defined(__aarch64__)
    if constexpr (Fused)
        return vfmaq_f32(sum, w, x);
#endif
    return vaddq_f32(sum, vmulq_f32(w, x));
}

template <bool Fused, int NB, int NT, class InputTransform, class OutputTransform>
CRISPASR_CPU_PACKED_CONV1D_NO_CONTRACT inline void tile_neon(const PackedConv1d& conv, const float* input,
                                                             float* output, int t, int block, int k0, int k1,
                                                             InputTransform input_transform,
                                                             OutputTransform output_transform) {
    CRISPASR_CPU_PACKED_CONV1D_CLANG_NO_CONTRACT
    constexpr int W = 4;
    const std::size_t ic_n = static_cast<std::size_t>(conv.input_channels);
    const std::size_t block_size = ic_n * conv.kernel * W;
    float32x4_t acc[NT][NB];
    CRISPASR_CPU_PACKED_CONV1D_UNROLL
    for (int r = 0; r < NT; ++r) {
        CRISPASR_CPU_PACKED_CONV1D_UNROLL
        for (int j = 0; j < NB; ++j)
            acc[r][j] = vld1q_f32(conv.bias.data() + (block + j) * W);
    }
    for (int k = k0; k < k1; ++k) {
        const float* in =
            input + static_cast<std::ptrdiff_t>(t + k * conv.dilation - conv.left_padding) * conv.input_channels;
        const float* wk = conv.weights.data() + block * block_size + k * ic_n * W;
        for (std::size_t ic = 0; ic < ic_n; ++ic) {
            float32x4_t w[NB];
            CRISPASR_CPU_PACKED_CONV1D_UNROLL
            for (int j = 0; j < NB; ++j)
                w[j] = vld1q_f32(wk + j * block_size + ic * W);
            CRISPASR_CPU_PACKED_CONV1D_UNROLL
            for (int r = 0; r < NT; ++r) {
                const float32x4_t x = vdupq_n_f32(input_transform(in[r * ic_n + ic]));
                CRISPASR_CPU_PACKED_CONV1D_UNROLL
                for (int j = 0; j < NB; ++j)
                    acc[r][j] = add_product_neon<Fused>(acc[r][j], w[j], x);
            }
        }
    }
    CRISPASR_CPU_PACKED_CONV1D_UNROLL
    for (int r = 0; r < NT; ++r) {
        CRISPASR_CPU_PACKED_CONV1D_UNROLL
        for (int j = 0; j < NB; ++j) {
            float* out = output + static_cast<std::size_t>(t + r) * conv.row_stride() + (block + j) * W;
            vst1q_f32(out, acc[r][j]);
            for (int lane = 0; lane < W; ++lane)
                out[lane] = output_transform(out[lane]);
        }
    }
}

// The tiles for run_tiled(). Together with the weights and a product they fit the registers.
template <bool Fused> struct NeonTile {
#if defined(__aarch64__)
    static constexpr int blocks = 4, frames = 4;
#else
    static constexpr int blocks = 2, frames = 4; // 16 registers
#endif
    template <int NB, int NT, class InputTransform, class OutputTransform>
    static void run(const PackedConv1d& conv, const float* input, float* output, int t, int block, int k0, int k1,
                    InputTransform input_transform, OutputTransform output_transform) {
        tile_neon<Fused, NB, NT>(conv, input, output, t, block, k0, k1, input_transform, output_transform);
    }
};
#endif

#if CRISPASR_CPU_PACKED_CONV1D_WASM
template <int NB, int NT, class InputTransform, class OutputTransform>
inline void tile_wasm(const PackedConv1d& conv, const float* input, float* output, int t, int block, int k0, int k1,
                      InputTransform input_transform, OutputTransform output_transform) {
    constexpr int W = 4;
    const std::size_t ic_n = static_cast<std::size_t>(conv.input_channels);
    const std::size_t block_size = ic_n * conv.kernel * W;
    const std::size_t stride = conv.row_stride();
    v128_t acc[NT][NB];
    for (int r = 0; r < NT; ++r)
        for (int j = 0; j < NB; ++j)
            acc[r][j] = wasm_v128_load(conv.bias.data() + (block + j) * W);
    for (int k = k0; k < k1; ++k) {
        const float* in =
            input + static_cast<std::ptrdiff_t>(t + k * conv.dilation - conv.left_padding) * conv.input_channels;
        const float* wk = conv.weights.data() + block * block_size + k * ic_n * W;
        for (std::size_t ic = 0; ic < ic_n; ++ic) {
            v128_t w[NB];
            for (int j = 0; j < NB; ++j)
                w[j] = wasm_v128_load(wk + j * block_size + ic * W);
            for (int r = 0; r < NT; ++r) {
                const v128_t x = wasm_f32x4_splat(input_transform(in[r * ic_n + ic]));
                for (int j = 0; j < NB; ++j)
                    acc[r][j] = wasm_f32x4_add(acc[r][j], wasm_f32x4_mul(w[j], x));
            }
        }
    }
    for (int r = 0; r < NT; ++r) {
        for (int j = 0; j < NB; ++j) {
            float* out = output + static_cast<std::size_t>(t + r) * stride + (block + j) * W;
            wasm_v128_store(out, acc[r][j]);
            for (int lane = 0; lane < W; ++lane)
                out[lane] = output_transform(out[lane]);
        }
    }
}

struct WasmTile {
    static constexpr int blocks = 2, frames = 4; // 16 registers on x86, and no fused multiply-add
    template <int NB, int NT, class InputTransform, class OutputTransform>
    static void run(const PackedConv1d& conv, const float* input, float* output, int t, int block, int k0, int k1,
                    InputTransform input_transform, OutputTransform output_transform) {
        tile_wasm<NB, NT>(conv, input, output, t, block, k0, k1, input_transform, output_transform);
    }
};
#endif

#if CRISPASR_CPU_PACKED_CONV1D_X86
#if defined(__clang__)
#define CRISPASR_CPU_PACKED_CONV1D_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define CRISPASR_CPU_PACKED_CONV1D_TARGET_AVX512 __attribute__((target("avx512f")))
#else
#define CRISPASR_CPU_PACKED_CONV1D_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define CRISPASR_CPU_PACKED_CONV1D_TARGET_AVX512 __attribute__((target("avx512f")))
#endif

template <bool Fused, int NB, int NT, class InputTransform, class OutputTransform>
CRISPASR_CPU_PACKED_CONV1D_TARGET_AVX2 CRISPASR_CPU_PACKED_CONV1D_NO_CONTRACT inline void tile_avx2(
    const PackedConv1d& conv, const float* input, float* output, int t, int block, int k0, int k1,
    InputTransform input_transform, OutputTransform output_transform) {
    CRISPASR_CPU_PACKED_CONV1D_CLANG_NO_CONTRACT
    constexpr int W = 8;
    const std::size_t ic_n = static_cast<std::size_t>(conv.input_channels);
    const std::size_t block_size = ic_n * conv.kernel * W;
    __m256 acc[NT][NB];
    CRISPASR_CPU_PACKED_CONV1D_UNROLL
    for (int r = 0; r < NT; ++r) {
        CRISPASR_CPU_PACKED_CONV1D_UNROLL
        for (int j = 0; j < NB; ++j)
            acc[r][j] = _mm256_loadu_ps(conv.bias.data() + (block + j) * W);
    }
    for (int k = k0; k < k1; ++k) {
        const float* in =
            input + static_cast<std::ptrdiff_t>(t + k * conv.dilation - conv.left_padding) * conv.input_channels;
        const float* wk = conv.weights.data() + block * block_size + k * ic_n * W;
        for (std::size_t ic = 0; ic < ic_n; ++ic) {
            __m256 w[NB];
            CRISPASR_CPU_PACKED_CONV1D_UNROLL
            for (int j = 0; j < NB; ++j)
                w[j] = _mm256_loadu_ps(wk + j * block_size + ic * W);
            CRISPASR_CPU_PACKED_CONV1D_UNROLL
            for (int r = 0; r < NT; ++r) {
                const __m256 x = _mm256_set1_ps(input_transform(in[r * ic_n + ic]));
                CRISPASR_CPU_PACKED_CONV1D_UNROLL
                for (int j = 0; j < NB; ++j)
                    if constexpr (Fused)
                        acc[r][j] = _mm256_fmadd_ps(w[j], x, acc[r][j]);
                    else
                        acc[r][j] = _mm256_add_ps(acc[r][j], _mm256_mul_ps(w[j], x));
            }
        }
    }
    CRISPASR_CPU_PACKED_CONV1D_UNROLL
    for (int r = 0; r < NT; ++r) {
        CRISPASR_CPU_PACKED_CONV1D_UNROLL
        for (int j = 0; j < NB; ++j) {
            float* out = output + static_cast<std::size_t>(t + r) * conv.row_stride() + (block + j) * W;
            _mm256_storeu_ps(out, acc[r][j]);
            for (int lane = 0; lane < W; ++lane)
                out[lane] = output_transform(out[lane]);
        }
    }
}

// The tiles for run_tiled(). Together with the weights and a product they fit the registers.
template <bool Fused> struct Avx2Tile {
    static constexpr int blocks = 2, frames = 5;
    template <int NB, int NT, class InputTransform, class OutputTransform>
    static void run(const PackedConv1d& conv, const float* input, float* output, int t, int block, int k0, int k1,
                    InputTransform input_transform, OutputTransform output_transform) {
        tile_avx2<Fused, NB, NT>(conv, input, output, t, block, k0, k1, input_transform, output_transform);
    }
};

template <bool Fused, int NB, int NT, class InputTransform, class OutputTransform>
CRISPASR_CPU_PACKED_CONV1D_TARGET_AVX512 CRISPASR_CPU_PACKED_CONV1D_NO_CONTRACT inline void tile_avx512(
    const PackedConv1d& conv, const float* input, float* output, int t, int block, int k0, int k1,
    InputTransform input_transform, OutputTransform output_transform) {
    CRISPASR_CPU_PACKED_CONV1D_CLANG_NO_CONTRACT
    constexpr int W = 16;
    const std::size_t ic_n = static_cast<std::size_t>(conv.input_channels);
    const std::size_t block_size = ic_n * conv.kernel * W;
    __m512 acc[NT][NB];
    CRISPASR_CPU_PACKED_CONV1D_UNROLL
    for (int r = 0; r < NT; ++r) {
        CRISPASR_CPU_PACKED_CONV1D_UNROLL
        for (int j = 0; j < NB; ++j)
            acc[r][j] = _mm512_loadu_ps(conv.bias.data() + (block + j) * W);
    }
    for (int k = k0; k < k1; ++k) {
        const float* in =
            input + static_cast<std::ptrdiff_t>(t + k * conv.dilation - conv.left_padding) * conv.input_channels;
        const float* wk = conv.weights.data() + block * block_size + k * ic_n * W;
        for (std::size_t ic = 0; ic < ic_n; ++ic) {
            __m512 w[NB];
            CRISPASR_CPU_PACKED_CONV1D_UNROLL
            for (int j = 0; j < NB; ++j)
                w[j] = _mm512_loadu_ps(wk + j * block_size + ic * W);
            CRISPASR_CPU_PACKED_CONV1D_UNROLL
            for (int r = 0; r < NT; ++r) {
                const __m512 x = _mm512_set1_ps(input_transform(in[r * ic_n + ic]));
                CRISPASR_CPU_PACKED_CONV1D_UNROLL
                for (int j = 0; j < NB; ++j)
                    if constexpr (Fused)
                        acc[r][j] = _mm512_fmadd_ps(w[j], x, acc[r][j]);
                    else
                        acc[r][j] = _mm512_add_ps(acc[r][j], _mm512_mul_ps(w[j], x));
            }
        }
    }
    CRISPASR_CPU_PACKED_CONV1D_UNROLL
    for (int r = 0; r < NT; ++r) {
        CRISPASR_CPU_PACKED_CONV1D_UNROLL
        for (int j = 0; j < NB; ++j) {
            float* out = output + static_cast<std::size_t>(t + r) * conv.row_stride() + (block + j) * W;
            _mm512_storeu_ps(out, acc[r][j]);
            for (int lane = 0; lane < W; ++lane)
                out[lane] = output_transform(out[lane]);
        }
    }
}

// The tiles for run_tiled(). Together with the weights and a product they fit the registers.
template <bool Fused> struct Avx512Tile {
    static constexpr int blocks = 3, frames = 8;
    template <int NB, int NT, class InputTransform, class OutputTransform>
    static void run(const PackedConv1d& conv, const float* input, float* output, int t, int block, int k0, int k1,
                    InputTransform input_transform, OutputTransform output_transform) {
        tile_avx512<Fused, NB, NT>(conv, input, output, t, block, k0, k1, input_transform, output_transform);
    }
};
#endif

template <class Tile, int NB, int NT, class InputTransform, class OutputTransform>
inline void run_frames(const PackedConv1d& conv, const float* input, float* output, int& t, int end, int block, int k0,
                       int k1, InputTransform input_transform, OutputTransform output_transform) {
    for (; t + NT <= end; t += NT)
        Tile::template run<NB, NT>(conv, input, output, t, block, k0, k1, input_transform, output_transform);
}

template <class Tile, int NB, class InputTransform, class OutputTransform>
inline void run_blocks(const PackedConv1d& conv, const float* input, float* output, int frames, int begin, int end,
                       int& block, int block_end, InputTransform input_transform, OutputTransform output_transform) {
    // all taps lie within the input for frames [inner_begin, inner_end)
    const int inner_begin = conv.left_padding;
    const int inner_end = frames - ((conv.kernel - 1) * conv.dilation - conv.left_padding);
    for (; block + NB <= block_end; block += NB) {
        int t = begin;
        while (t < end) {
            if (t >= inner_begin && t < inner_end) {
                const int stop = std::min(end, inner_end);
                run_frames<Tile, NB, Tile::frames>(conv, input, output, t, stop, block, 0, conv.kernel, input_transform,
                                                   output_transform);
                // The rest in halves: in short inputs, one frame at a time would take longer than all tiles.
                run_frames<Tile, NB, Tile::frames / 2>(conv, input, output, t, stop, block, 0, conv.kernel,
                                                       input_transform, output_transform);
                if (Tile::frames >= 8)
                    run_frames<Tile, NB, 2>(conv, input, output, t, stop, block, 0, conv.kernel, input_transform,
                                            output_transform);
                run_frames<Tile, NB, 1>(conv, input, output, t, stop, block, 0, conv.kernel, input_transform,
                                        output_transform);
                continue;
            }
            int k0 = 0, k1 = conv.kernel;
            while (k0 < k1 && t + k0 * conv.dilation - conv.left_padding < 0)
                ++k0;
            while (k1 > k0 && t + (k1 - 1) * conv.dilation - conv.left_padding >= frames)
                --k1;
            run_frames<Tile, NB, 1>(conv, input, output, t, t + 1, block, k0, k1, input_transform, output_transform);
        }
    }
}

template <class Tile, class InputTransform, class OutputTransform>
inline void run_tiled(const PackedConv1d& conv, const float* input, float* output, int frames, int begin, int end,
                      int block, int block_end, InputTransform input_transform, OutputTransform output_transform) {
    run_blocks<Tile, Tile::blocks>(conv, input, output, frames, begin, end, block, block_end, input_transform,
                                   output_transform);
    if (Tile::blocks > 2)
        run_blocks<Tile, 2>(conv, input, output, frames, begin, end, block, block_end, input_transform,
                            output_transform);
    run_blocks<Tile, 1>(conv, input, output, frames, begin, end, block, block_end, input_transform, output_transform);
}

#undef CRISPASR_CPU_PACKED_CONV1D_UNROLL
#undef CRISPASR_CPU_PACKED_CONV1D_TARGET_AVX2
#undef CRISPASR_CPU_PACKED_CONV1D_TARGET_AVX512
#undef CRISPASR_CPU_PACKED_CONV1D_CLANG_NO_CONTRACT
#undef CRISPASR_CPU_PACKED_CONV1D_NO_CONTRACT

} // namespace detail

template <class InputTransform, class OutputTransform>
inline void PackedConv1d::run_rows(const float* input, float* output, int frames, int begin, int end,
                                   InputTransform input_transform, OutputTransform output_transform) const {
    run_rows_of_blocks(input, output, frames, begin, end, 0, output_channels / width, input_transform,
                       output_transform);
}

template <class InputTransform, class OutputTransform>
inline void PackedConv1d::run_rows_of_blocks(const float* input, float* output, int frames, int begin, int end,
                                             int block_begin, int block_end, InputTransform input_transform,
                                             OutputTransform output_transform) const {
    assert(valid());
    assert(input && output && frames >= 0 && begin >= 0 && begin <= end); // end may lie after frames, see run_rows
    assert(block_begin >= 0 && block_begin <= block_end && block_end <= output_channels / width);
    const auto tiles = [&](auto tile) {
        detail::run_tiled<decltype(tile)>(*this, input, output, frames, begin, end, block_begin, block_end,
                                          input_transform, output_transform);
    };
    switch (isa) {
#if CRISPASR_CPU_PACKED_CONV1D_X86
    case Isa::avx512f:
        fused ? tiles(detail::Avx512Tile<true>{}) : tiles(detail::Avx512Tile<false>{});
        return;
    case Isa::avx2:
        fused ? tiles(detail::Avx2Tile<true>{}) : tiles(detail::Avx2Tile<false>{});
        return;
#endif
#if CRISPASR_CPU_PACKED_CONV1D_NEON
    case Isa::neon:
        fused ? tiles(detail::NeonTile<true>{}) : tiles(detail::NeonTile<false>{});
        return;
#endif
#if CRISPASR_CPU_PACKED_CONV1D_WASM
    case Isa::wasm:
        tiles(detail::WasmTile{});
        return;
#endif
    default:
        detail::run_scalar_rows(*this, input, output, frames, begin, end, block_begin, block_end, input_transform,
                                output_transform);
        return;
    }
}

// A convolution whose weights are used once: "same" padding, input and output [T][C], weights [OC][IC][K].
inline bool conv1d_same(const float* input, float* output, int frames, const float* weights, const float* bias,
                        int kernel_size, int n_input_channels, int n_output_channels, int dilation, int n_threads) {
    PackedConv1d conv;
    if (!conv.reset(weights, bias, kernel_size, n_input_channels, n_output_channels, dilation,
                    (kernel_size - 1) * dilation / 2))
        return false;
    // 4M multiply-adds are worth a thread
    core_parallel::for_each_chunk_work(frames, n_threads, (uint64_t)kernel_size * n_input_channels * n_output_channels,
                                       1u << 22,
                                       [&](int begin, int end) { conv.run_rows(input, output, frames, begin, end); });
    return true;
}

} // namespace core_cpu_conv1d

#undef CRISPASR_CPU_PACKED_CONV1D_X86
#undef CRISPASR_CPU_PACKED_CONV1D_NEON
#undef CRISPASR_CPU_PACKED_CONV1D_WASM
