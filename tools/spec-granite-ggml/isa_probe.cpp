// SPDX-License-Identifier: MIT
// Fixed-input matmul diagnostic. A model-free kernel result cannot qualify
// the Granite Speech 5.0 autoregressive decoder's full prompt logits.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#if defined(__x86_64__) && !defined(_MSC_VER)
#define GGML_REPACK_X86_VARIANTS
#include "ggml-cpu/arch/x86/repack-variants.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace {
using Floats = std::vector<float>;

struct Buffer {
    ggml_backend_buffer_t value;
    ~Buffer() { if (value) ggml_backend_buffer_free(value); }
};
struct Context {
    ggml_context* value;
    ~Context() { ggml_free(value); }
};
struct Backend {
    ggml_backend_t value;
    ~Backend() { ggml_backend_free(value); }
};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

Floats matmul(ggml_backend_t cpu, ggml_backend_buffer_type_t buft, ggml_type type, int k, int n, int rows,
              const std::vector<uint8_t>& weights, const Floats& x) {
    Context wc{ggml_init({ggml_tensor_overhead() * 2, nullptr, true})};
    Context c{ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true})};
    require(wc.value && c.value, "metadata allocation");
    auto* wt = ggml_new_tensor_2d(wc.value, type, k, n);
    auto* xt = ggml_new_tensor_2d(c.value, GGML_TYPE_F32, k, rows);
    auto* y = ggml_mul_mat(c.value, wt, xt);
    Buffer wb{ggml_backend_alloc_ctx_tensors_from_buft(wc.value, buft)};
    require(wb.value && ggml_backend_supports_op(cpu, y), "unsupported requested matrix buffer");
    ggml_backend_tensor_set(wt, weights.data(), 0, weights.size());
    auto* graph = ggml_new_graph(c.value);
    ggml_build_forward_expand(graph, y);
    Buffer buf{ggml_backend_alloc_ctx_tensors(c.value, cpu)};
    require(buf.value != nullptr, "tensor allocation");
    ggml_backend_tensor_set(xt, x.data(), 0, ggml_nbytes(xt));
    require(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS, "matmul compute");
    Floats result(rows * n);
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
    return result;
}

void run(const std::filesystem::path& out) {
    Backend backend{ggml_backend_cpu_init()};
    require(backend.value != nullptr, "CPU backend");
    ggml_backend_cpu_set_n_threads(backend.value, 4);
    auto dev = ggml_backend_get_device(backend.value);
    auto extras = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t pack = nullptr;
    for (auto bs = extras ? extras(dev) : nullptr; bs && *bs; ++bs)
        if (std::strcmp(ggml_backend_buft_name(*bs), "CPU_REPACK") == 0) pack = *bs;
    require(pack != nullptr, "CPU_REPACK unavailable");
    constexpr int k = 2048, n = 128;
    Floats f(k * n), x(k * 137);
    uint32_t seed = 123456;
    auto next = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return (float(int(seed >> 8) % 65536) - 32768) / 32768.f;
    };
    for (auto& v : f) v = .09f * next();
    for (auto& v : x) v = next();
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_F16}) {
        std::vector<uint8_t> weights(ggml_row_size(type, k) * n);
        ggml_quantize_chunk(type, f.data(), weights.data(), 0, n, k, nullptr);
        Floats dequant(k * n);
        const auto to_float = ggml_get_type_traits(type)->to_float;
        for (int j = 0; j < n; ++j)
            to_float(weights.data() + j * ggml_row_size(type, k), dequant.data() + j * k, k);
        for (int rows : {1, 4, 13, 137}) for (bool packed : {false, true}) {
            if (packed && type == GGML_TYPE_F16) continue; // not a repacked type
            const auto result = matmul(backend.value, packed ? pack : ggml_backend_cpu_buffer_type(),
                                       type, k, n, rows, weights, x);
            double error = 0, norm = 0;
            for (int i = 0; i < rows; ++i) for (int j = 0; j < n; ++j) {
                double ref = 0;
                for (int z = 0; z < k; ++z) ref += double(dequant[j * k + z]) * x[i * k + z];
                const double delta = ref - result[i * n + j];
                error += delta * delta;
                norm += ref * ref;
            }
            const double rel = std::sqrt(error / norm);
            // Compare against a double dot of dequantized weights and F32
            // inputs; activation quantization accounts for the small error.
            require(std::isfinite(rel) && rel < (type == GGML_TYPE_F16 ? 1e-5 : .02), "reference dot error");
            const auto name = std::string(ggml_type_name(type)) + "-" + std::to_string(rows) +
                              (packed ? "-pack" : "-plain");
            auto* file = std::fopen((out / (name + ".f32")).string().c_str(), "wb");
            require(file != nullptr, "output open");
            const auto written = std::fwrite(result.data(), sizeof(float), result.size(), file);
            const int closed = std::fclose(file);
            require(written == result.size() && closed == 0, "output write");
            std::printf("%s error=%.9g\n", name.c_str(), rel);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
#if defined(__x86_64__) && !defined(_MSC_VER)
        // Same CPUID/XGETBV detector as the actual dispatch code. A ceiling
        // that falls back to another level is not a valid test of that ISA.
        require(std::to_string(ggml_repack_x86_level()) == argv[2], "requested ISA not available");
#else
        require(false, "x86 ISA comparison requires x86-64");
#endif
        run(argv[1]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
