// SPDX-License-Identifier: MIT
// Full-vocabulary, fixed-prompt LM head diagnostic for streamed decoder state.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#if defined(__x86_64__) && !defined(_MSC_VER)
#define GGML_REPACK_X86_VARIANTS
#include "ggml-cpu/arch/x86/repack-variants.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int D = 2048, T = 129, V = 100353;
struct Ctx {
    ggml_context* p;
    ~Ctx() { ggml_free(p); }
};
struct Buf {
    ggml_backend_buffer_t p;
    ~Buf() {
        if (p)
            ggml_backend_buffer_free(p);
    }
};
struct Cpu {
    ggml_backend_t p;
    ~Cpu() { ggml_backend_free(p); }
};
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <typename X> std::vector<X> read_exact(const char* path, size_t count) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    require(f && f.tellg() == std::streamoff(count * sizeof(X)), "wrong tensor size");
    std::vector<X> xs(count);
    f.seekg(0);
    require(bool(f.read(reinterpret_cast<char*>(xs.data()), count * sizeof(X))), "read tensor");
    return xs;
}
void run(bool q8, const char* head, const char* norm, const char* state, const char* output) {
    Cpu cpu{ggml_backend_cpu_init()};
    require(cpu.p != nullptr, "CPU initialization");
    ggml_backend_cpu_set_n_threads(cpu.p, 4);
    Ctx wc{ggml_init({ggml_tensor_overhead() * 3, nullptr, true})};
    Ctx c{ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true})};
    require(wc.p && c.p, "metadata allocation");
    auto* w = ggml_new_tensor_2d(wc.p, q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16, D, V);
    auto* n = ggml_new_tensor_1d(wc.p, GGML_TYPE_F32, D);
    Buf wb{ggml_backend_alloc_ctx_tensors(wc.p, cpu.p)};
    require(wb.p != nullptr, "head buffer allocation");
    ggml_backend_buffer_set_usage(wb.p, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto ns = read_exact<float>(norm, D);
    ggml_backend_tensor_set(n, ns.data(), 0, ggml_nbytes(n));

    // Stream source rows into the plain weight buffer, avoiding a second
    // complete matrix allocation. The physical shape stays 2048 x 100353;
    // no vocabulary tiling that could alter dispatch.
    std::ifstream f(head, std::ios::binary | std::ios::ate);
    require(f && f.tellg() == std::streamoff(size_t(D) * V * sizeof(ggml_fp16_t)), "head byte size");
    f.seekg(0);
    const auto row_size = ggml_row_size(w->type, D);
    std::vector<ggml_fp16_t> raw(D);
    std::vector<float> fp(D);
    std::vector<uint8_t> quant(row_size);
    const auto convert = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    require(convert != nullptr, "Q8 conversion");
    ggml_quantize_init(GGML_TYPE_Q8_0);
    for (int j = 0; j < V; ++j) {
        require(bool(f.read(reinterpret_cast<char*>(raw.data()), D * sizeof(ggml_fp16_t))), "read head row");
        if (q8) {
            ggml_fp16_to_fp32_row(raw.data(), fp.data(), D);
            convert(fp.data(), quant.data(), D);
            ggml_backend_tensor_set(w, quant.data(), j * row_size, row_size);
        } else {
            ggml_backend_tensor_set(w, raw.data(), j * row_size, row_size);
        }
    }

    auto* x = ggml_new_tensor_2d(c.p, GGML_TYPE_F32, D, T);
    auto* normalized = ggml_mul(c.p, ggml_rms_norm(c.p, x, 1e-5f), n);
    auto* last = ggml_reshape_2d(c.p, ggml_view_1d(c.p, normalized, D, size_t(T - 1) * D * sizeof(float)), D, 1);
    auto* y = ggml_scale(c.p, ggml_mul_mat(c.p, w, last), 1.f / 8.f);
    auto* graph = ggml_new_graph(c.p);
    ggml_build_forward_expand(graph, y);
    Buf b{ggml_backend_alloc_ctx_tensors(c.p, cpu.p)};
    require(b.p != nullptr, "head graph allocation");
    auto values = read_exact<float>(state, D * T);
    ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
    require(ggml_backend_graph_compute(cpu.p, graph) == GGML_STATUS_SUCCESS, "head compute");
    std::vector<float> logits(V);
    ggml_backend_tensor_get(y, logits.data(), 0, ggml_nbytes(y));
    require(std::all_of(logits.begin(), logits.end(), [](float a) { return std::isfinite(a); }), "nonfinite logits");
    std::ofstream out(output, std::ios::binary);
    require(bool(out.write(reinterpret_cast<const char*>(logits.data()), ggml_nbytes(y))) && bool(out.flush()),
            "write logits");
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 7)
        return 2;
    try {
#if defined(__x86_64__) && !defined(_MSC_VER)
        require(std::to_string(ggml_repack_x86_level()) == argv[1], "requested ISA not active");
#else
        require(false, "x86 dispatch probe requires x86-64");
#endif
        require(std::string(argv[2]) == "q8" || std::string(argv[2]) == "f16", "matrix mode");
        run(std::string(argv[2]) == "q8", argv[3], argv[4], argv[5], argv[6]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
