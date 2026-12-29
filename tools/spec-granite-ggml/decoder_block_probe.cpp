// SPDX-License-Identifier: MIT
// Test-only, one real Granite 2B decoder block; never a model acceptance gate.
#include "core/granite_llm.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#if defined(__x86_64__) && !defined(_MSC_VER)
#define GGML_REPACK_X86_VARIANTS
#include "ggml-cpu/arch/x86/repack-variants.h"
#endif

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
constexpr int D = 2048, T = 129, MAX_CTX = 4096;
struct Context {
    ggml_context* p;
    ~Context() { ggml_free(p); }
};
struct Buffer {
    ggml_backend_buffer_t p;
    ~Buffer() {
        if (p)
            ggml_backend_buffer_free(p);
    }
};
struct Backend {
    ggml_backend_t p;
    ~Backend() { ggml_backend_free(p); }
};
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <typename V> std::vector<V> read(const fs::path& path, size_t count) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    require(f && f.tellg() == std::streamoff(count * sizeof(V)), "bad exact input size");
    std::vector<V> v(count);
    f.seekg(0);
    require(bool(f.read(reinterpret_cast<char*>(v.data()), count * sizeof(V))), "input read");
    return v;
}
void save(const fs::path& path, ggml_tensor* t) {
    require(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t), "output type/shape");
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    require(std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }), "nonfinite output");
    std::ofstream f(path, std::ios::binary);
    require(bool(f.write(reinterpret_cast<const char*>(v.data()), ggml_nbytes(t))) && bool(f.flush()), "output write");
}
ggml_backend_buffer_type_t repack(ggml_backend_t cpu) {
    auto dev = ggml_backend_get_device(cpu);
    auto extras = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    for (auto bs = extras ? extras(dev) : nullptr; bs && *bs; ++bs)
        if (std::strcmp(ggml_backend_buft_name(*bs), "CPU_REPACK") == 0)
            return *bs;
    throw std::runtime_error("CPU_REPACK unavailable");
}
void run(const fs::path& weights, const fs::path& input, const fs::path& out, bool first, bool q8) {
    Backend cpu{ggml_backend_cpu_init()};
    require(cpu.p != nullptr, "CPU initialization");
    ggml_backend_cpu_set_n_threads(cpu.p, 4);
    // The full model's runtime Q8 copies share one buffer. Its odd-sized
    // vocabulary matrix cannot be packed; model that common plain buffer here.
    // Probe the actual buffer trait rather than assuming it.
    auto pack = repack(cpu.p);
    {
        Context c{ggml_init({ggml_tensor_overhead() * 2, nullptr, true})};
        auto* head = ggml_new_tensor_2d(c.p, GGML_TYPE_Q8_0, D, 100353);
        Buffer b{ggml_backend_alloc_ctx_tensors_from_buft(c.p, pack)};
        require(b.p && !head->extra, "unexpected packed Q8 head: recheck model buffer policy");
    }
    Context wc{ggml_init({ggml_tensor_overhead() * 12, nullptr, true})};
    Context pc{ggml_init({ggml_tensor_overhead() * 12, nullptr, true})};
    Context c{ggml_init({ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(512, false), nullptr, true})};
    require(wc.p && pc.p && c.p, "metadata allocation");
    struct Weight {
        const char* name;
        ggml_type original;
        ggml_tensor* t;
    };
    std::vector<Weight> w;
    auto make = [&](const char* name, ggml_type type, int k, int n) {
        const auto final_type = q8 && type == GGML_TYPE_F16 ? GGML_TYPE_Q8_0 : type;
        auto ctx = type == GGML_TYPE_Q4_K ? pc.p : wc.p;
        auto* t = n == 1 ? ggml_new_tensor_1d(ctx, final_type, k) : ggml_new_tensor_2d(ctx, final_type, k, n);
        w.push_back({name, type, t});
        return t;
    };
    core_granite_llm::LayerWeights b{};
    b.attn_norm_w = make("attn_norm", GGML_TYPE_F32, D, 1);
    b.attn_q_w = make("attn_q", GGML_TYPE_Q4_K, D, D);
    b.attn_k_w = make("attn_k", GGML_TYPE_Q4_K, D, 512);
    b.attn_v_w = make("attn_v", GGML_TYPE_F16, D, 512);
    b.attn_out_w = make("attn_output", GGML_TYPE_Q4_K, D, D);
    b.ffn_norm_w = make("ffn_norm", GGML_TYPE_F32, D, 1);
    b.ffn_gate_w = make("ffn_gate", GGML_TYPE_Q4_K, D, 4096);
    b.ffn_up_w = make("ffn_up", GGML_TYPE_Q4_K, D, 4096);
    b.ffn_down_w = make("ffn_down", GGML_TYPE_F16, 4096, D);
    Buffer plain{ggml_backend_alloc_ctx_tensors(wc.p, cpu.p)};
    Buffer packed{ggml_backend_alloc_ctx_tensors_from_buft(pc.p, pack)};
    require(plain.p && packed.p, "weight allocation");
    ggml_backend_buffer_set_usage(plain.p, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(packed.p, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto& i : w) {
        auto* t = i.t;
        if (i.original == GGML_TYPE_Q4_K)
            require(t->extra != nullptr, "missing repack kernel");
        auto raw =
            read<uint8_t>(weights / (std::string(i.name) + ".bin"), ggml_row_size(i.original, t->ne[0]) * t->ne[1]);
        if (i.original != t->type) {
            std::vector<uint8_t> v(ggml_nbytes(t));
            std::vector<float> row(t->ne[0]);
            auto cvt = ggml_get_type_traits_cpu(t->type)->from_float;
            require(cvt != nullptr, "missing row quantizer");
            ggml_quantize_init(t->type);
            for (int j = 0; j < t->ne[1]; ++j) {
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(raw.data()) + j * t->ne[0], row.data(),
                                      t->ne[0]);
                cvt(row.data(), v.data() + j * ggml_row_size(t->type, t->ne[0]), t->ne[0]);
            }
            raw.swap(v);
        }
        ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
    }

    Context kc{ggml_init({ggml_tensor_overhead() * 3, nullptr, true})};
    auto* k = ggml_new_tensor_4d(kc.p, GGML_TYPE_F16, 128, MAX_CTX, 4, 1);
    auto* v = ggml_new_tensor_4d(kc.p, GGML_TYPE_F16, 128, MAX_CTX, 4, 1);
    Buffer cache{ggml_backend_alloc_ctx_tensors(kc.p, cpu.p)};
    require(cache.p != nullptr, "KV allocation");
    ggml_backend_buffer_clear(cache.p, 0);
    auto* graph = ggml_new_graph_custom(c.p, 512, false);
    auto* x = ggml_new_tensor_2d(c.p, GGML_TYPE_F32, D, T);
    auto* pos = ggml_new_tensor_1d(c.p, GGML_TYPE_I32, T);
    auto* mask = ggml_new_tensor_2d(c.p, GGML_TYPE_F16, T, T);
    core_granite_llm::Hparams hp{1, D, 16, 4, 128, 1e-5f, 10000.f, 12.f, .0078125f, .22f, {}};
    require(core_granite_llm::configure_yarn(hp.rope, 4.f, 4096, 1.13862943649292f, 32.f, 1.f), "YaRN");
    auto* residual = first ? ggml_scale(c.p, x, hp.embedding_multiplier) : x;
    auto* norm = ggml_mul(c.p, ggml_rms_norm(c.p, residual, hp.rms_eps), b.attn_norm_w);
    auto* attn = core_attn::kv_self_attn(c.p, graph, norm, b.attn_q_w, b.attn_k_w, b.attn_v_w, b.attn_out_w, nullptr,
                                         nullptr, pos, mask, k, v, 0, 0, core_granite_llm::attention_params(hp));
    auto* after_attn = ggml_add(c.p, residual, ggml_scale(c.p, attn, hp.residual_multiplier));
    auto* fn = ggml_mul(c.p, ggml_rms_norm(c.p, after_attn, hp.rms_eps), b.ffn_norm_w);
    auto* ff = core_ffn::swiglu(c.p, fn, b.ffn_gate_w, b.ffn_up_w, b.ffn_down_w);
    auto* result = ggml_add(c.p, after_attn, ggml_scale(c.p, ff, hp.residual_multiplier));
    const std::pair<const char*, ggml_tensor*> stages[] = {{"norm", norm},   {"attn", attn}, {"after_attn", after_attn},
                                                           {"ffn_norm", fn}, {"ffn", ff},    {"block", result}};
    for (auto& stage : stages)
        ggml_set_output(stage.second);
    ggml_build_forward_expand(graph, result);
    Buffer work{ggml_backend_alloc_ctx_tensors(c.p, cpu.p)};
    require(work.p != nullptr, "graph allocation");
    auto embeds = read<float>(input, D * T);
    std::vector<int32_t> positions(T);
    std::vector<ggml_fp16_t> m(T * T);
    for (int j = 0; j < T; ++j) {
        positions[j] = j;
        for (int i = 0; i < T; ++i)
            m[j * T + i] = ggml_fp32_to_fp16(i <= j ? 0.f : -INFINITY);
    }
    ggml_backend_tensor_set(x, embeds.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    require(ggml_backend_graph_compute(cpu.p, graph) == GGML_STATUS_SUCCESS, "graph compute");
    for (auto& stage : stages)
        save(out / (std::string(stage.first) + ".f32"), stage.second);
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
        run(argv[3], argv[4], argv[5], std::string(argv[6]) == "first", std::string(argv[2]) == "q8");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
