
#include "scnet_fft.h"
#include "scnet_shift.h"
#include "scnet_lstm.h"
#include <limits>

#if SCNET_ACT_X86
SCNET_ACT_AVX2 void inspect_avx2(const float* x, float* sigmoid, float* tanh, int n) {
    int k = 0;
    for (; k + 7 < n; k += 8) {
        const auto value = _mm256_loadu_ps(x + k);
        _mm256_storeu_ps(sigmoid + k, scnet_activation::sigmoid_avx2(value));
        _mm256_storeu_ps(tanh + k, scnet_activation::tanh_avx2(value));
    }
    for (; k < n; ++k) {
        sigmoid[k] = 1.0f / (1.0f + std::exp(-x[k]));
        tanh[k] = std::tanh(x[k]);
    }
}

SCNET_ACT_AVX512 void inspect_avx512(const float* x, float* sigmoid, float* tanh, int n) {
    int k = 0;
    for (; k + 15 < n; k += 16) {
        const auto value = _mm512_loadu_ps(x + k);
        _mm512_storeu_ps(sigmoid + k, scnet_activation::sigmoid_avx512(value));
        _mm512_storeu_ps(tanh + k, scnet_activation::tanh_avx512(value));
    }
    // Preserve the existing eight-lane and scalar treatment of every tail.
    inspect_avx2(x + k, sigmoid + k, tanh + k, n - k);
}
SCNET_ACT_AVX2 void inspect_exp_avx2(const float* x, float* output, int n) {
    int k = 0;
    for (; k + 7 < n; k += 8)
        _mm256_storeu_ps(output + k, scnet_activation::exp_avx2(_mm256_loadu_ps(x + k)));
    for (; k < n; ++k) output[k] = std::exp(x[k]);
}
SCNET_ACT_AVX512 void inspect_exp_avx512(const float* x, float* output, int n) {
    int k = 0;
    for (; k + 15 < n; k += 16)
        _mm512_storeu_ps(output + k, scnet_activation::exp_avx512(_mm512_loadu_ps(x + k)));
    inspect_exp_avx2(x + k, output + k, n - k);
}
#endif
#if SCNET_ACT_NEON
void inspect_neon(const float* x, float* sigmoid, float* tanh, int n) {
    int k = 0;
    for (; k + 3 < n; k += 4) {
        const auto value = vld1q_f32(x + k);
        vst1q_f32(sigmoid + k, scnet_activation::sigmoid_neon(value));
        vst1q_f32(tanh + k, scnet_activation::tanh_neon(value));
    }
    for (; k < n; ++k) {
        sigmoid[k] = 1.0f / (1.0f + std::exp(-x[k]));
        tanh[k] = std::tanh(x[k]);
    }
}
#endif
extern "C" {

int scnet_math_x86_supported(int lanes) {
#if SCNET_ACT_X86
    if (lanes == 16) return scnet_activation::avx512_supported();
    if (lanes == 8) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    return 0;
}
int scnet_math_x86_functions(const float* x, float* exponential, float* sigmoid,
                              float* tanh, int n, int lanes) {
    // Never enter a target-attributed function on an unsupported CPU/OS.
    if (!scnet_math_x86_supported(lanes)) return -1;
#if SCNET_ACT_X86
    if (lanes == 16) {
        inspect_exp_avx512(x, exponential, n);
        inspect_avx512(x, sigmoid, tanh, n);
    } else {
        inspect_exp_avx2(x, exponential, n);
        inspect_avx2(x, sigmoid, tanh, n);
    }
    return 0;
#else
    return -1;
#endif
}
int scnet_math_x86_update(const float* gates, float* cell, float* hidden,
                           float* output, int width, int lanes) {
    if (!scnet_math_x86_supported(lanes)) return -1;
#if SCNET_ACT_X86
    if (lanes == 16) scnet_activation::avx512_update(gates, cell, hidden, output, width);
    else scnet_activation::avx2_update(gates, cell, hidden, output, width);
    return 0;
#else
    return -1;
#endif
}
const char* scnet_math_gate_kernel() {
    return scnet_activation::selected_kernel().name;
}
void scnet_math_activations(const float* x, float* sigmoid, float* tanh,
                           float* scalar_sigmoid, float* scalar_tanh, int n) {
    for (int k = 0; k < n; ++k) {
        scalar_sigmoid[k] = 1.0f / (1.0f + std::exp(-x[k]));
        scalar_tanh[k] = std::tanh(x[k]);
    }
    const auto kernel = scnet_activation::fastest_kernel();
#if SCNET_ACT_X86
    if (std::strcmp(kernel.name, "avx512_fma") == 0) {
        inspect_avx512(x, sigmoid, tanh, n);
        return;
    }
    if (std::strcmp(kernel.name, "avx2_fma") == 0) {
        inspect_avx2(x, sigmoid, tanh, n);
        return;
    }
#endif
#if SCNET_ACT_NEON
    if (std::strcmp(kernel.name, "neon") == 0) {
        inspect_neon(x, sigmoid, tanh, n);
        return;
    }
#endif
    std::copy_n(scalar_sigmoid, n, sigmoid);
    std::copy_n(scalar_tanh, n, tanh);
}
void scnet_math_gate_update(const float* gates, float* cell, float* hidden,
                            float* output, int width, int scalar) {
    const auto apply = scalar ? scnet_activation::scalar_update : scnet_activation::fastest_kernel().update;
    apply(gates, cell, hidden, output, width);
}
int scnet_math_fft(float* real, float* imag, int n) {
    try {
        scnet_fft::Plan plan(n);
        scnet_fft::Plan::Scratch scratch;
        plan.transform(real, imag, scratch);
        return 0;
    } catch (...) { return -1; }
}
void scnet_math_rng(uint64_t seed, int upper, int n, int* result) {
    scnet_detail::PythonRandom random(seed);
    for (int i = 0; i < n; ++i) result[i] = random.randint(upper);
}
void scnet_math_lstm(const float* pf, const float* pr, const float* wf, const float* wr,
                     const float* bf, const float* br, float* output,
                     int hidden, int batch, int steps, int threads) {
    for (int worker = 0; worker < threads; ++worker) {
        const int begin = int(int64_t(batch) * worker / threads);
        const int end = int(int64_t(batch) * (worker + 1) / threads);
        if (begin == end) continue;
        scnet_detail::LstmScratch scratch(end - begin, hidden);
        scnet_detail::lstm_direction(pf, wf, bf, output, hidden, batch, steps,
                                    false, begin, end, false, scratch);
        scnet_detail::lstm_direction(pr, wr, br, output, hidden, batch, steps,
                                    true, begin, end, false, scratch);
    }
}
void scnet_math_lstm_bias(const float* pf, const float* pr, const float* wf, const float* wr,
                          const float* bf, const float* br, const float* input_bf, const float* input_br,
                          float* output, int hidden, int batch, int steps, int threads, int profile) {
    for (int worker = 0; worker < threads; ++worker) {
        const int begin = int(int64_t(batch) * worker / threads);
        const int end = int(int64_t(batch) * (worker + 1) / threads);
        if (begin == end) continue;
        scnet_detail::LstmScratch scratch(end - begin, hidden);
        scnet_detail::LstmTiming timing;
        scnet_detail::lstm_direction(pf, wf, bf, output, hidden, batch, steps,
                                    false, begin, end, false, scratch, profile ? &timing : nullptr, input_bf);
        scnet_detail::lstm_direction(pr, wr, br, output, hidden, batch, steps,
                                    true, begin, end, false, scratch, profile ? &timing : nullptr, input_br);
    }
}
void scnet_math_lstm_strided(const float* pf, const float* pr, const float* wf, const float* wr,
                             const float* bf, const float* br, const float* input_bf, const float* input_br,
                             float* output, int hidden, int batch, int steps, int threads, int profile,
                             size_t projection_row_stride) {
    for (int worker = 0; worker < threads; ++worker) {
        const int begin = int(int64_t(batch) * worker / threads);
        const int end = int(int64_t(batch) * (worker + 1) / threads);
        if (begin == end) continue;
        scnet_detail::LstmScratch scratch(end - begin, hidden);
        scnet_detail::LstmTiming timing;
        scnet_detail::lstm_direction(pf, wf, bf, output, hidden, batch, steps,
                                    false, begin, end, false, scratch, profile ? &timing : nullptr,
                                    input_bf, projection_row_stride);
        scnet_detail::lstm_direction(pr, wr, br, output, hidden, batch, steps,
                                    true, begin, end, false, scratch, profile ? &timing : nullptr,
                                    input_br, projection_row_stride);
    }
}
}
