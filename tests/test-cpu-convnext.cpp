// core/cpu_convnext.h against the exact GELU and a plain convolution.
#include <catch2/catch_test_macros.hpp>

#include "core/cpu_convnext.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <random>
#include <vector>

TEST_CASE("cpu_convnext: GELU matches the scalar erf form", "[unit][convnext]") {
    std::vector<float> x;
    for (int i = -120000; i <= 120000; i++)
        x.push_back((float)i * 1e-4f);
    for (float v : {-1e4f, -40.0f, 40.0f, 1e4f, 0.0f, 1e-20f})
        x.push_back(v);
    namespace detail = core_cpu_convnext::detail;
    std::vector<detail::GeluBlock> forms = {detail::gelu_erf_block};
#if CRISPASR_CPU_CONVNEXT_X86
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        forms.push_back(detail::gelu_erf_block_avx2);
    if (__builtin_cpu_supports("avx512f"))
        forms.push_back(detail::gelu_erf_block_avx512);
#endif
    for (size_t form = 0; form < forms.size(); form++) {
        CAPTURE(form);
        std::vector<float> y(x.size());
        detail::gelu_erf_blocks(forms[form], x.data(), y.data(), (int64_t)x.size());
        double worst = 0.0, sum = 0.0;
        for (size_t i = 0; i < x.size(); i++) {
            // The scalar form ggml_gelu_erf uses.
            const float expected = 0.5f * x[i] * (1.0f + std::erf(x[i] * 0.70710678118654752f));
            const double error = ((double)y[i] - expected) / std::max(1.0, std::fabs((double)expected));
            worst = std::max(worst, std::fabs(error));
            sum += error;
        }
        CHECK(worst < 2.5e-7);                   // one or two units in the last place
        CHECK(std::fabs(sum / x.size()) < 1e-9); // and no drift to one side
    }
}

TEST_CASE("cpu_convnext: causal depthwise convolution", "[unit][convnext]") {
    constexpr int kChannels = 19, kTaps = 7;
    for (const ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (const auto [frames, dilation] : {std::pair{1, 1},
                                              {3, 1},
                                              {7, 1},
                                              {50, 1}, // fewer frames than taps, threads or both, too
                                              {1, 3},
                                              {20, 3},
                                              {50, 9},
                                              {60, 9}}) {
            ggml_backend_t backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(backend, 4);
            ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true});
            ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kChannels, frames);
            ggml_tensor* kernel = ggml_new_tensor_3d(ctx, type, kTaps, 1, kChannels);
            ggml_tensor* bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kChannels);
            REQUIRE(core_cpu_convnext::dw_conv_supported(kernel, bias));
            CHECK_FALSE(core_cpu_convnext::dw_conv_supported(kernel, nullptr));
            ggml_tensor* conv = core_cpu_convnext::causal_dw_conv(ctx, x, kernel, bias, dilation);
            ggml_tensor* gelu = core_cpu_convnext::gelu_erf(ctx, conv);
            ggml_set_output(conv);
            ggml_cgraph* gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, gelu);
            ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            REQUIRE(buffer != nullptr);

            std::vector<float> in((size_t)kChannels * frames), w((size_t)kChannels * kTaps), b(kChannels);
            for (size_t i = 0; i < in.size(); i++)
                in[i] = std::sin((float)i * 0.31f);
            for (size_t i = 0; i < w.size(); i++)
                w[i] = (float)((int)(i * 37 % 65) - 32) / 32.0f; // exact in F16
            for (size_t i = 0; i < b.size(); i++)
                b[i] = 0.1f * (float)i;
            ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(bias, b.data(), 0, ggml_nbytes(bias));
            if (type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> half(w.size());
                ggml_fp32_to_fp16_row(w.data(), half.data(), (int64_t)w.size());
                ggml_backend_tensor_set(kernel, half.data(), 0, ggml_nbytes(kernel));
            } else {
                ggml_backend_tensor_set(kernel, w.data(), 0, ggml_nbytes(kernel));
            }
            REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            std::vector<float> got(in.size()), activated(in.size()), expected_gelu(in.size());
            ggml_backend_tensor_get(conv, got.data(), 0, ggml_nbytes(conv));
            ggml_backend_tensor_get(gelu, activated.data(), 0, ggml_nbytes(gelu));

            double worst = 0.0;
            for (int t = 0; t < frames; t++)
                for (int c = 0; c < kChannels; c++) {
                    double sum = b[(size_t)c];
                    for (int k = 0; k < kTaps; k++) {
                        const int from = t - (kTaps - 1 - k) * dilation;
                        if (from >= 0)
                            sum += (double)w[(size_t)(c * kTaps + k)] * in[(size_t)(from * kChannels + c)];
                    }
                    worst = std::max(worst, std::fabs(got[(size_t)(t * kChannels + c)] - sum));
                }
            INFO("frames " << frames << ", dilation " << dilation << ", type " << ggml_type_name(type));
            CHECK(worst < 2e-6);
            core_cpu_convnext::gelu_erf(got.data(), expected_gelu.data(), (int64_t)got.size());
            CHECK(activated == expected_gelu);

            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            ggml_backend_free(backend);
        }
    }
}

TEST_CASE("cpu_convnext: depthwise convolution with repeated ends", "[unit][convnext]") {
    constexpr int kChannels = 19;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (const auto [frames, taps, dilation, left] :
         {std::array{1, 5, 1, 2}, {3, 5, 8, 16}, {50, 5, 4, 8}, {50, 7, 2, 12}, {40, 3, 1, 0}}) {
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, 4);
        ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true});
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kChannels, frames);
        ggml_tensor* kernel = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, taps, 1, kChannels);
        ggml_tensor* bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kChannels);
        ggml_tensor* conv = core_cpu_convnext::edge_dw_conv(ctx, x, kernel, bias, dilation, left);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, conv);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        REQUIRE(buffer != nullptr);
        std::vector<float> xv(ggml_nelements(x)), kv(ggml_nelements(kernel)), bv(kChannels), out(xv.size());
        for (auto* v : {&xv, &kv, &bv})
            for (float& f : *v)
                f = uniform(rng);
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(kernel, kv.data(), 0, ggml_nbytes(kernel));
        ggml_backend_tensor_set(bias, bv.data(), 0, ggml_nbytes(bias));
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(conv, out.data(), 0, ggml_nbytes(conv));
        for (int t = 0; t < frames; t++)
            for (int c = 0; c < kChannels; c++) {
                double sum = bv[c];
                for (int k = 0; k < taps; k++)
                    sum += (double)kv[c * taps + k] *
                           xv[std::clamp(t - left + k * dilation, 0, frames - 1) * kChannels + c];
                REQUIRE(std::fabs(out[t * kChannels + c] - sum) < 2e-6);
            }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
}
