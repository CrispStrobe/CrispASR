#pragma once

// The RoPE scaling of Llama 3.1 and later ("rope_type": "llama3") as a tensor for ggml_rope_ext. Every Llama 3.2
// fine-tune inherits it. It slows the rotations with a wavelength above 2048 positions, so a port without it runs and
// speaks and nothing points at the difference. CRISPASR_LLAMA3_ROPE=0 leaves it out, for comparisons.

#include "core/crispasr_env.h"
#include "core/gguf_loader.h"
#include "csm_rope.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace llama3_rope {

struct config {
    std::string type = "llama3"; // "none": plain RoPE
    float factor = 32.0f;
    float low_freq_factor = 1.0f;
    float high_freq_factor = 4.0f;
    uint32_t original_max_pos = 8192;
};

// Reads <prefix>.rope_scaling_type and the four numbers. GGUFs from before these keys keep the values of Llama 3.2.
inline config read_config(gguf_context* g, const std::string& prefix) {
    config c;
    c.type = core_gguf::kv_str(g, (prefix + ".rope_scaling_type").c_str(), c.type.c_str());
    c.factor = core_gguf::kv_f32(g, (prefix + ".rope_scaling_factor").c_str(), c.factor);
    c.low_freq_factor = core_gguf::kv_f32(g, (prefix + ".rope_low_freq_factor").c_str(), c.low_freq_factor);
    c.high_freq_factor = core_gguf::kv_f32(g, (prefix + ".rope_high_freq_factor").c_str(), c.high_freq_factor);
    c.original_max_pos = core_gguf::kv_u32(g, (prefix + ".rope_orig_max_pos").c_str(), c.original_max_pos);
    return c;
}

// Holds the factors on a backend for as long as graphs refer to them.
struct factors {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor* tensor = nullptr; // null: plain RoPE

    factors() = default;
    factors(const factors&) = delete;
    factors& operator=(const factors&) = delete;

    void free() {
        if (buf)
            ggml_backend_buffer_free(buf);
        if (ctx)
            ggml_free(ctx);
        buf = nullptr;
        ctx = nullptr;
        tensor = nullptr;
    }

    bool init(const config& c, int head_dim, float theta, ggml_backend_t backend, const char* tag) {
        free();
        const char* env = crispasr_env::get("CRISPASR_LLAMA3_ROPE");
        if (c.type == "none" || (env && env[0] == '0'))
            return true;
        const std::vector<float> values =
            c.type == "llama3" ? csm_rope::frequency_factors(head_dim, theta, c.factor, c.low_freq_factor,
                                                             c.high_freq_factor, c.original_max_pos)
                               : std::vector<float>();
        if (values.empty()) {
            fprintf(stderr, "%s: unsupported RoPE scaling '%s'\n", tag, c.type.c_str());
            return false;
        }
        ctx = ggml_init({ggml_tensor_overhead() + 64, nullptr, true});
        if (!ctx)
            return false;
        tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t)values.size());
        ggml_set_name(tensor, "rope_factors");
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            fprintf(stderr, "%s: no memory for the RoPE factors\n", tag);
            free();
            return false;
        }
        ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
        return true;
    }
};

} // namespace llama3_rope
