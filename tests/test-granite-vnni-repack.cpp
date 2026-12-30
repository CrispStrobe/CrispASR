// SPDX-License-Identifier: MIT
// Actual synthetic GGUF load, never a full-model numerical qualification.
#include "core/gguf_loader.h"
#include "core/ggml_cpu_backend.h"
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(bool result, const char* message) {
    if (!result) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

static void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

int main() {
    constexpr int64_t width = 256, rows = 64;
    const char* path = "granite-vnni-repack-policy-test.gguf";
    set_env("CRISPASR_GGUF_EXTRA_BUFT", "CPU_REPACK");
    set_env("CRISPASR_GGUF_REPACK", "1");
    ggml_backend_t backend = core_cpu_backend::init();
    check(backend != nullptr, "CPU backend");
    const auto policy = core_gguf::VnniRepackPolicy::PreferPlainCpuRepack;
    const auto normal = core_gguf::VnniRepackPolicy::AllowOverride;
    check(core_gguf::packed_is_faster(true), "normal forced policy must allow packing");
    check(core_gguf::packed_is_faster(true, normal), "explicit normal policy changed");
    const bool pack_all = core_gguf::packed_is_faster(true, policy);
    bool vnni = core_cpu_backend::has_feature("AVX512_VNNI") || core_cpu_backend::has_feature("AVX_VNNI");
#ifndef GGML_BACKEND_DL
    vnni = vnni || ggml_cpu_has_avx512_vnni() || ggml_cpu_has_avx_vnni();
#endif
    // A build without CPU_REPACK cannot pack this fixture in either arm.
    const bool can_pack = core_gguf::repack_buft_accepts(GGML_TYPE_Q4_K, width, rows, false);
    if (vnni && can_pack)
        check(!pack_all, "VNNI protected policy packed Q4_K");

    std::vector<float> weights((size_t)(width * rows));
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = std::sin((float)i * .07f);
    ggml_context* ctx = ggml_init({1 << 20, nullptr, false});
    check(ctx != nullptr, "fixture context");
    gguf_context* g = gguf_init_empty();
    check(g != nullptr, "fixture GGUF");
    ggml_tensor* tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, width, rows);
    ggml_set_name(tensor, "blk.0.attn_q.weight");
    ggml_quantize_chunk(GGML_TYPE_Q4_K, weights.data(), tensor->data, 0, rows, width, nullptr);
    const size_t weight_bytes = ggml_nbytes(tensor);
    std::vector<uint8_t> original_bytes(weight_bytes);
    std::memcpy(original_bytes.data(), tensor->data, weight_bytes);
    gguf_add_tensor(g, tensor);
    check(gguf_write_to_file(g, path, false), "write synthetic fixture");
    gguf_free(g);
    ggml_free(ctx);

    const auto is_matrix = [](const char*, void*) { return true; };
    constexpr int64_t n_vectors = 129;
    std::vector<float> input((size_t)(width * n_vectors));
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = std::cos((float)i * .019f);
    core_cpu_backend::set_n_threads(backend, 1);
    auto plain_product = [&](ggml_tensor* weight) {
        std::vector<uint8_t> loaded(weight_bytes);
        ggml_backend_tensor_get(weight, loaded.data(), 0, loaded.size());
        check(loaded == original_bytes, "plain Q4_K weight bytes changed");
        ggml_context* graph_ctx = ggml_init({1 << 20, nullptr, true});
        check(graph_ctx != nullptr, "matmul context");
        ggml_tensor* x = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32, width, n_vectors);
        ggml_tensor* y = ggml_mul_mat(graph_ctx, weight, x);
        ggml_cgraph* graph = ggml_new_graph(graph_ctx);
        ggml_build_forward_expand(graph, y);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(graph_ctx, backend);
        check(buffer != nullptr, "matmul buffers");
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "plain matmul failed");
        std::vector<float> result((size_t)(rows * n_vectors));
        ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
        for (const float v : result)
            check(std::isfinite(v), "nonfinite matmul");
        ggml_backend_buffer_free(buffer);
        ggml_free(graph_ctx);
        return result;
    };
    std::vector<float> protected_product;
    for (const auto p : {normal, policy}) {
        core_gguf::WeightLoad wl;
        int n_packed = -1;
        check(core_gguf::load_weights_repack_if_faster(path, backend, is_matrix, nullptr, "vnni-policy-test", wl,
                                                       &n_packed, true, p),
              "load synthetic Q4_K");
        const int expected = can_pack && (p == normal || pack_all) ? 1 : 0;
        std::printf("policy=%s supports_q4_pack=%d pack_all=%d packed=%d expected=%d\n",
                    p == normal ? "normal" : "protected", can_pack, pack_all, n_packed, expected);
        check(n_packed == expected, "actual repack count");
        check(wl.tensors.count("blk.0.attn_q.weight") == 1, "loaded tensor missing");
        check(wl.tensors["blk.0.attn_q.weight"]->type == GGML_TYPE_Q4_K, "changed tensor type");
        if (p == policy && n_packed == 0)
            protected_product = plain_product(wl.tensors["blk.0.attn_q.weight"]);
        core_gguf::free_weights(wl);
    }
    if (!protected_product.empty()) {
        set_env("CRISPASR_GGUF_REPACK", "0");
        core_gguf::WeightLoad plain;
        int n_packed = -1;
        check(core_gguf::load_weights_repack_if_faster(path, backend, is_matrix, nullptr, "plain-control", plain,
                                                       &n_packed, true),
              "load plain control");
        check(n_packed == 0, "plain control unexpectedly packed");
        const auto control = plain_product(plain.tensors.at("blk.0.attn_q.weight"));
        check(protected_product.size() == control.size() &&
                  std::memcmp(protected_product.data(), control.data(), control.size() * sizeof(float)) == 0,
              "protected matmul differs from plain reference");
        std::printf("plain bytes and %zu matmul values bit-exact\n", control.size());
        core_gguf::free_weights(plain);
        set_env("CRISPASR_GGUF_REPACK", "1");
    }
    ggml_backend_free(backend);
    std::remove(path);

    // Non-CPU_REPACK overrides retain the previous policy.
    set_env("CRISPASR_GGUF_EXTRA_BUFT", "AMX");
    check(core_gguf::packed_is_faster(true, policy) == core_gguf::packed_is_faster(true), "AMX override changed");
    set_env("CRISPASR_GGUF_EXTRA_BUFT", "");
    if (!vnni || core_gguf::amx_available())
        check(core_gguf::packed_is_faster(true, policy) == core_gguf::packed_is_faster(true), "other default changed");
    else if (can_pack)
        check(!core_gguf::packed_is_faster(true, policy), "native VNNI default should be plain without AMX");
    std::puts("PASS: synthetic Q4_K load and scoped VNNI layout");
}
