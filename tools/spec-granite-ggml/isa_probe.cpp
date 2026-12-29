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
#include <fstream>
#include <algorithm>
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

template <typename T>
std::vector<T> read_exact(const std::filesystem::path& path, size_t count) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    require(in && in.tellg() == std::streamoff(count * sizeof(T)), "incorrect pinned tensor slice size");
    std::vector<T> values(count);
    in.seekg(0);
    require(bool(in.read(reinterpret_cast<char*>(values.data()), count * sizeof(T))), "tensor slice read failed");
    return values;
}

void write_values(const std::filesystem::path& path, const Floats& values) {
    require(std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }), "nonfinite projection");
    std::ofstream out(path, std::ios::binary);
    require(bool(out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float))) &&
                bool(out.flush()), "write projection");
}

// Exact first-layer input preparation from core/granite_llm.h, including
// the pinned model's embedding multiplier and RMS-normalization weights.
// This is a fixed prompted first-layer projection, not a decoder replay.
Floats normalize(ggml_backend_t cpu, const Floats& embeds, const Floats& norm) {
    Context c{ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true})};
    require(c.value != nullptr, "norm graph metadata");
    auto* e = ggml_new_tensor_2d(c.value, GGML_TYPE_F32, 2048, 129);
    auto* w = ggml_new_tensor_1d(c.value, GGML_TYPE_F32, 2048);
    auto* x = ggml_mul(c.value, ggml_rms_norm(c.value, ggml_scale(c.value, e, 12.0f), 1e-5f), w);
    auto* graph = ggml_new_graph(c.value);
    ggml_build_forward_expand(graph, x);
    Buffer b{ggml_backend_alloc_ctx_tensors(c.value, cpu)};
    require(b.value != nullptr, "norm graph allocation");
    ggml_backend_tensor_set(e, embeds.data(), 0, ggml_nbytes(e));
    ggml_backend_tensor_set(w, norm.data(), 0, ggml_nbytes(w));
    require(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS, "norm graph compute");
    Floats result(2048 * 129);
    ggml_backend_tensor_get(x, result.data(), 0, ggml_nbytes(x));
    return result;
}

void real_first_layer(const std::filesystem::path& input, const std::filesystem::path& out) {
    constexpr int k = 2048, prompt = 129;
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
    const auto embeds = read_exact<float>(input / "embeds.f32", k * prompt);
    const auto norm = read_exact<float>(input / "blk.0.attn_norm.weight.bin", k);
    const auto x = normalize(backend.value, embeds, norm);
    write_values(out / "norm.f32", x);
    for (const char* proj : {"q", "k", "v"}) {
        const int n = std::strcmp(proj, "q") == 0 ? 2048 : 512;
        const auto original = std::strcmp(proj, "v") == 0 ? GGML_TYPE_F16 : GGML_TYPE_Q4_K;
        auto raw = read_exact<uint8_t>(input / (std::string("blk.0.attn_") + proj + ".weight.bin"),
                                       ggml_row_size(original, k) * n);
        for (auto type : {original, GGML_TYPE_Q8_0}) {
            if (type == GGML_TYPE_Q8_0 && original != GGML_TYPE_F16) continue;
            std::vector<uint8_t> weights = raw;
            if (type == GGML_TYPE_Q8_0) {
                // Same F16 -> F32 -> Q8_0 SIMD row conversion as
                // core_gguf::quantize_matrices_q8, without loading the model.
                weights.resize(ggml_row_size(type, k) * n);
                Floats row(k);
                auto convert = ggml_get_type_traits_cpu(type)->from_float;
                require(convert != nullptr, "missing native row conversion");
                ggml_quantize_init(type);
                for (int j = 0; j < n; ++j) {
                    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(raw.data()) + j * k, row.data(), k);
                    convert(row.data(), weights.data() + j * ggml_row_size(type, k), k);
                }
            }
            for (int rows : {1, 4, 13, 129}) {
                // Preserve the actual last prompt row while exercising both
                // matrix-vector and larger prefill shapes.
                Floats tail(x.end() - rows * k, x.end());
                for (bool packed : {false, true}) {
                    if (packed && type == GGML_TYPE_F16) continue;
                    auto y = matmul(backend.value, packed ? pack : ggml_backend_cpu_buffer_type(),
                                    type, k, n, rows, weights, tail);
                    const auto name = std::string(proj) + "-" + ggml_type_name(type) + "-" +
                                      std::to_string(rows) + (packed ? "-pack" : "-plain");
                    write_values(out / (name + ".f32"), y);
                    std::printf("%s %zu values\n", name.c_str(), y.size());
                }
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) return 2;
    try {
#if defined(__x86_64__) && !defined(_MSC_VER)
        // Same CPUID/XGETBV detector as the actual dispatch code. A ceiling
        // that falls back to another level is not a valid test of that ISA.
        require(std::to_string(ggml_repack_x86_level()) == argv[2], "requested ISA not available");
#else
        require(false, "x86 ISA comparison requires x86-64");
#endif
        if (argc == 3) run(argv[1]);
        else real_first_layer(argv[3], argv[1]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
