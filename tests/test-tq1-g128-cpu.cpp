// Verify the on-disk block against independent expected values, not ggml's own packer.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

static bool gguf_accepts_type(unsigned char type) {
    // One tensor, no KV pairs, 256 weights; a zero-filled payload fits either F32 or the packed layout.
    const std::array<unsigned char, 64 + 256 * sizeof(float)> gguf = {
        'G', 'G', 'U', 'F', 3, 0, 0, 0,
        1, 0, 0, 0, 0, 0, 0, 0,  // tensor count
        0, 0, 0, 0, 0, 0, 0, 0,  // KV count
        1, 0, 0, 0, 0, 0, 0, 0, 'w',
        1, 0, 0, 0,             // rank
        0, 1, 0, 0, 0, 0, 0, 0, // row width
        type, 0, 0, 0,          // tensor type
    };
    auto* meta = gguf_init_from_buffer(gguf.data(), gguf.size(), {true, nullptr});
    if (!meta)
        return false;
    gguf_free(meta);
    return true;
}

static bool rejects_stock_plugin(const char* path) {
    bool mismatch = false;
    ggml_log_set([](ggml_log_level, const char* text, void* data) {
        if (std::strstr(text, "incompatible API version"))
            *static_cast<bool*>(data) = true;
    }, &mismatch);
    const auto plugin = ggml_backend_load(path);
    ggml_log_set(nullptr, nullptr);
    return !plugin && mismatch;
}

int main(int argc, char** argv) {
    constexpr auto packed_type = static_cast<ggml_type>(96);
    if (GGML_TYPE_COUNT <= 96 || ggml_blck_size(packed_type) != 256 || ggml_type_size(packed_type) != 56) {
        std::fprintf(stderr, "missing packed type 96 (256 weights in 56 bytes)\n");
        return 1;
    }
    if (!gguf_accepts_type(0) || !gguf_accepts_type(96)) {
        std::fprintf(stderr, "GGUF rejected the valid test tensor\n");
        return 1;
    }
    for (unsigned char id : {44, 95, 97}) {
        if (gguf_accepts_type(id)) {
            std::fprintf(stderr, "unassigned tensor id %u was accepted\n", static_cast<unsigned>(id));
            return 1;
        }
    }
    // A stock plugin can accidentally be on PATH; it is not compatible with this type table.
    if (argc >= 2 && !rejects_stock_plugin(argv[1])) {
        std::fprintf(stderr, "stock module was not rejected for an incompatible API version\n");
        return 1;
    }
#ifdef GGML_BACKEND_DL
    if (argc == 3)
        ggml_backend_load_all_from_path(argv[2]);
    else
        ggml_backend_load_all();
#endif
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) {
        std::fprintf(stderr, "no matching ggml CPU backend was registered\n");
        return 1;
    }
    // The first group is all +1 at fp16 scale 1; the second is all -1 at fp16 scale 2.
    std::array<unsigned char, 2 * 56> packed{};
    std::fill_n(packed.begin(), 24, 255);
    packed[48] = packed[49] = 253;
    packed[53] = 0x3c;
    packed[55] = 0x40;
    // In the second block, base-3 digits 20111 encode +1 at element 0 and -1 at element 16 in the first group.
    std::fill_n(packed.begin() + 56, 48, 128);
    std::fill_n(packed.begin() + 56 + 48, 4, 127);
    packed[56] = 185;
    packed[56 + 53] = 0x3c;

    ggml_context* ctx = ggml_init({64 * 1024, nullptr, true});
    ggml_tensor* weights = ggml_new_tensor_2d(ctx, packed_type, 512, 1);
    ggml_tensor* input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 3);
    std::array<float, 1536> values{};
    std::fill_n(values.data(), 512, 1.0f);
    values[272] = -1.0f;
    std::fill_n(values.data() + 512, 512, 2.0f);
    std::fill_n(values.data() + 640, 128, -2.0f);
    ggml_tensor* output = ggml_mul_mat(ctx, weights, input);
    ggml_cgraph* graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, output);
    auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buffer || !ggml_backend_supports_op(cpu, output)) {
        std::fprintf(stderr, "CPU backend cannot allocate or execute packed matmul\n");
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(cpu);
        return 1;
    }
    ggml_backend_tensor_set(weights, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(input, values.data(), 0, sizeof(values));
    const auto status = ggml_backend_graph_compute(cpu, graph);
    std::array<float, 3> out{};
    std::array<unsigned char, 2 * 56> stored{};
    if (status == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(output, out.data(), 0, sizeof(out));
        ggml_backend_tensor_get(weights, stored.data(), 0, stored.size());
    }
    const bool ok = status == GGML_STATUS_SUCCESS && std::fabs(out[0] + 126.0f) <= 0.01f &&
                    std::fabs(out[1] - 768.0f) <= 0.01f && out[2] == 0.0f &&
                    stored == packed;
    if (!ok)
        std::fprintf(stderr, "packed matmul: status=%d actual=[%g,%g,%g] expected=[-126,768,0]\n",
                     status, out[0], out[1], out[2]);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
