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
#include <vector>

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

static bool rejects_offset_packed_view(ggml_backend_t backend, ggml_type packed_type, int rows) {
    auto* ctx = ggml_init({5 * ggml_tensor_overhead(), nullptr, true});
    auto* weights = ggml_new_tensor_2d(ctx, packed_type, 1024, rows + 1);
    auto* view = ggml_view_2d(ctx, weights, 1024, rows, weights->nb[1], weights->nb[1]);
    auto* input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 64);
    bool rejected = !ggml_backend_supports_op(backend, ggml_mul_mat(ctx, view, input));
    if (std::strncmp(ggml_backend_name(backend), "CUDA", 4) == 0) {
        // A packed view is metadata; materializing the unsupported view would invoke a CUDA copy kernel.
        rejected = rejected && ggml_backend_supports_op(backend, view) &&
            !ggml_backend_supports_op(backend, ggml_cont(ctx, view));
    }
    ggml_free(ctx);
    if (!rejected)
        std::fprintf(stderr, "%s did not enforce the packed view capability boundary\n", ggml_backend_name(backend));
    return rejected;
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
    const bool gpu_test = argc == 3 && std::strcmp(argv[1], "--device") == 0;
    // A stock plugin can accidentally be on PATH; it is not compatible with this type table.
    if (argc >= 2 && !gpu_test && !rejects_stock_plugin(argv[1])) {
        std::fprintf(stderr, "stock module was not rejected for an incompatible API version\n");
        return 1;
    }
#ifdef GGML_BACKEND_DL
    if (argc == 3 && !gpu_test)
        ggml_backend_load_all_from_path(argv[2]);
    else
        ggml_backend_load_all();
#endif
    ggml_backend_t backend = gpu_test ? ggml_backend_init_by_name(argv[2], nullptr)
                                      : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        std::fprintf(stderr, "no ggml backend for %s\n", gpu_test ? argv[2] : "CPU");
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

    std::array<float, 1536> values{};
    std::fill_n(values.data(), 512, 1.0f);
    values[272] = -1.0f;
    std::fill_n(values.data() + 512, 512, 2.0f);
    std::fill_n(values.data() + 640, 128, -2.0f);
    const float expected[] = {-126.0f, 768.0f, 0.0f};
    const auto exercise = [&](int k, int rows, int columns, bool reshape_weights = false) {
        ggml_context* ctx = ggml_init({64 * 1024, nullptr, true});
        ggml_tensor* weights = ggml_new_tensor_2d(ctx, packed_type, k, rows);
        ggml_tensor* input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, columns);
        ggml_tensor* projection_weights = reshape_weights ? ggml_reshape_2d(ctx, weights, k, rows) : weights;
        ggml_tensor* matmul = ggml_mul_mat(ctx, projection_weights, input);
        // The one-column projection plus bias must work even if the backend's usual quantized fusion cannot handle this type.
        ggml_tensor* bias = columns == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, rows) : nullptr;
        ggml_tensor* output = bias ? ggml_add(ctx, matmul, bias) : matmul;
        ggml_cgraph* graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graph, output);
        auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer || !ggml_backend_supports_op(backend, matmul) ||
            (bias && !ggml_backend_supports_op(backend, output))) {
            std::fprintf(stderr, "%s cannot allocate or execute packed matmul [%d,%d]\n",
                         ggml_backend_name(backend), rows, columns);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            return false;
        }
        std::vector<unsigned char> packed_rows(ggml_nbytes(weights));
        // Put the nonzero blocks at the end so a kernel that truncates a 4096-wide reduction fails the oracle.
        for (int row = 0; row < rows; ++row)
            if (row % 2 == 0)
                std::copy(packed.begin(), packed.end(), packed_rows.begin() + (row + 1) * weights->nb[1] - packed.size());
        std::vector<float> inputs(k * columns);
        for (int column = 0; column < columns; ++column)
            std::copy_n(values.begin() + 512 * (column % 3), 512, inputs.begin() + k * (column + 1) - 512);
        ggml_backend_tensor_set(weights, packed_rows.data(), 0, packed_rows.size());
        ggml_backend_tensor_set(input, inputs.data(), 0, inputs.size() * sizeof(float));
        constexpr float bias_value = 0.125f;
        if (bias) {
            const std::vector<float> bias_values(rows, bias_value);
            ggml_backend_tensor_set(bias, bias_values.data(), 0, bias_values.size() * sizeof(float));
        }
        const auto status = ggml_backend_graph_compute(backend, graph);
        bool ok = status == GGML_STATUS_SUCCESS;
        if (ok) {
            std::vector<float> output_values(rows * columns);
            std::vector<unsigned char> stored(packed_rows.size());
            ggml_backend_tensor_get(output, output_values.data(), 0, output_values.size() * sizeof(float));
            ggml_backend_tensor_get(weights, stored.data(), 0, stored.size());
            ok = stored == packed_rows;
            for (int col = 0; ok && col < columns; ++col) {
                for (int row = 0; ok && row < rows; ++row) {
                    const float actual = output_values[col * rows + row];
                    const float want = (row % 2 == 0 ? expected[col % 3] : 0.0f) + (bias ? bias_value : 0.0f);
                    ok = std::fabs(actual - want) <= 0.01f;
                    if (!ok)
                        std::fprintf(stderr, "%s packed matmul [%d,%d] (%d,%d): actual=%g expected=%g\n",
                                     ggml_backend_name(backend), rows, columns, row, col, actual, want);
                }
            }
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return ok;
    };
    const bool hexagon = gpu_test && std::strncmp(ggml_backend_name(backend), "HTP", 3) == 0;
    bool ok;
    if (hexagon) {
        // The experimental HTP solver supports only the actual model projection widths.
        ok = exercise(1024, 1024, 1) && exercise(1024, 2048, 9, true) &&
             exercise(1024, 4096, 11) && exercise(4096, 1024, 9) &&
             rejects_offset_packed_view(backend, packed_type, 1024);
    } else if (gpu_test) {
        ok = exercise(1024, 256, 1) && exercise(512, 256, 64) && exercise(4096, 259, 5) &&
             rejects_offset_packed_view(backend, packed_type, 7);
    } else {
        ok = exercise(512, 1, 3);
    }
    if (ok)
        std::printf("%s packed matmul passed\n", ggml_backend_name(backend));
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
