// AMX tile configuration is per-thread CPU state that every library in the process shares. ggml must not rely on
// finding its own after other code ran on the thread (PyTorch and oneDNN release or replace it), and must leave
// the other code's configuration as it was.
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>

namespace {

struct alignas(64) tile_config {
    uint8_t palette = 0, start_row = 0, reserved[14] = {};
    uint16_t colsb[16] = {};
    uint8_t rows[16] = {};
};
static_assert(sizeof(tile_config) == 64, "the CPU reads 64 bytes");

__attribute__((target("amx-tile"))) void release_tiles() {
    _tile_release();
}
__attribute__((target("amx-tile"))) void load_config(const tile_config& c) {
    _tile_loadconfig(&c);
}
__attribute__((target("amx-tile"))) tile_config stored_config() {
    tile_config c;
    _tile_storeconfig(&c);
    return c;
}

std::vector<float> multiply(ggml_backend_t cpu, ggml_tensor* w, const std::vector<float>& x) {
    const int64_t rows = (int64_t)x.size() / w->ne[0];
    ggml_context* g = ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true});
    ggml_tensor* in = ggml_new_tensor_2d(g, GGML_TYPE_F32, w->ne[0], rows);
    ggml_tensor* out = ggml_mul_mat(g, w, in);
    ggml_cgraph* gf = ggml_new_graph_custom(g, 8, false);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, cpu);
    ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
    std::vector<float> y;
    if (ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS) {
        y.resize((size_t)ggml_nelements(out));
        ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(g);
    return y;
}

} // namespace

int main() {
    ggml_backend_t cpu = core_cpu_backend::init();
    core_cpu_backend::set_n_threads(cpu, 1); // the calling thread does all the work
    const int64_t n = 64, m = 64, rows = 40;
    std::vector<float> weights((size_t)(n * m)), x((size_t)(n * rows));
    uint32_t state = 1;
    for (auto* v : {&weights, &x})
        for (float& f : *v) {
            state = state * 1664525u + 1013904223u;
            f = (float)(int32_t)state / 2147483648.0f;
        }
    ggml_context* g = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor* plain = ggml_new_tensor_2d(g, GGML_TYPE_Q8_0, n, m);
    ggml_backend_buffer_t plain_buf = ggml_backend_alloc_ctx_tensors(g, cpu);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, weights.data(), plain->data, 0, m, n, nullptr);
    ggml_context* packed_ctx = nullptr;
    ggml_backend_buffer_t packed_buf = nullptr;
    ggml_tensor* w = core_gguf::packed_copy(plain, cpu, /*prefer_amx=*/true, packed_ctx, packed_buf);
    int failures = 0;
    if (!w || std::strcmp(ggml_backend_buffer_name(packed_buf), "AMX") != 0) {
        std::puts("skipped: no AMX kernels on this CPU or in this build");
    } else {
        auto check = [&](bool ok, const char* what) {
            std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
            failures += !ok;
        };
        const auto expected = multiply(cpu, w, x);
        check(!expected.empty() && multiply(cpu, w, x) == expected, "repeated product");

        tile_config other; // a valid configuration with smaller tiles than ggml's
        other.palette = 1;
        for (int i = 0; i < 8; i++) {
            other.rows[i] = 2;
            other.colsb[i] = 8;
        }
        load_config(other);
        check(multiply(cpu, w, x) == expected, "product after other code configured the tiles");
        const tile_config after = stored_config();
        check(std::memcmp(&after, &other, sizeof(other)) == 0, "the other code's configuration survives");

        release_tiles();
        check(multiply(cpu, w, x) == expected, "product after other code released the tiles");
    }
    if (packed_buf)
        ggml_backend_buffer_free(packed_buf);
    if (packed_ctx)
        ggml_free(packed_ctx);
    ggml_backend_buffer_free(plain_buf);
    ggml_free(g);
    ggml_backend_free(cpu);
    return failures != 0;
}
#else
int main() {
    std::puts("skipped: AMX needs x86-64 Linux");
    return 0;
}
#endif
