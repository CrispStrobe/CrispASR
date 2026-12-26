// The AMX products against ggml's portable ones: every weight type, row counts around the 16 and 32 rows of the
// tiles, batches, and several ways to split the work. The output starts as NaN, so a kernel that adds to what was
// there, or skips a row, shows.
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

std::vector<float> noise(size_t n, uint32_t state) {
    std::vector<float> v(n);
    for (float& f : v) {
        state = state * 1664525u + 1013904223u;
        f = (float)(int32_t)state / 2147483648.0f;
    }
    return v;
}

std::vector<float> multiply(ggml_backend_t cpu, ggml_tensor* w, const std::vector<float>& x, int64_t rows,
                            int64_t batch) {
    ggml_context* g = ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true});
    ggml_tensor* in = ggml_new_tensor_3d(g, GGML_TYPE_F32, w->ne[0], rows, batch);
    ggml_tensor* out = ggml_mul_mat(g, w, in);
    ggml_cgraph* gf = ggml_new_graph_custom(g, 8, false);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, cpu);
    ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
    std::vector<float> y((size_t)ggml_nelements(out), std::numeric_limits<float>::quiet_NaN());
    ggml_backend_tensor_set(out, y.data(), 0, ggml_nbytes(out));
    if (ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS)
        ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(g);
    return y;
}

} // namespace

int main() {
    ggml_backend_t cpu = core_cpu_backend::init();
    int failures = 0, cases = 0;
    uint64_t hash = 1469598103934665603ull;
    for (ggml_type type :
         {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        const int64_t block = ggml_blck_size(type);
        for (int64_t blocks : {1, 3})
            for (int64_t m : {32, 96, 256}) {
                const int64_t n = blocks * block;
                const auto weights = noise((size_t)(n * m), 1);
                ggml_context* g = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
                ggml_tensor* plain = ggml_new_tensor_2d(g, type, n, m);
                ggml_backend_buffer_t plain_buf = ggml_backend_alloc_ctx_tensors(g, cpu);
                ggml_quantize_chunk(type, weights.data(), plain->data, 0, m, n, nullptr);
                ggml_context* packed_ctx = nullptr;
                ggml_backend_buffer_t packed_buf = nullptr;
                ggml_tensor* w = core_gguf::packed_copy(plain, cpu, /*prefer_amx=*/true, packed_ctx, packed_buf);
                if (w && std::strcmp(ggml_backend_buffer_name(packed_buf), "AMX") == 0)
                    for (int64_t rows : {1, 2, 15, 16, 17, 31, 32, 33, 98})
                        for (int64_t batch : {1, 3}) {
                            const auto x = noise((size_t)(n * rows * batch), 7);
                            core_cpu_backend::set_n_threads(cpu, 2);
                            const auto expected = multiply(cpu, plain, x, rows, batch);
                            std::vector<float> first;
                            for (int threads : {1, 2, 3, 4}) {
                                core_cpu_backend::set_n_threads(cpu, threads);
                                const auto y = multiply(cpu, w, x, rows, batch);
                                bool ok = threads == 1 || y == first; // the split must not change a bit
                                // the order of the float sums differs from the portable code
                                for (size_t i = 0; ok && i < y.size(); i++)
                                    ok = std::fabs(y[i] - expected[i]) <= 2e-6f * (float)n;
                                cases++;
                                if (!ok) {
                                    failures++;
                                    std::printf("FAIL: %s %dx%d rows %d batch %d threads %d\n", ggml_type_name(type),
                                                (int)n, (int)m, (int)rows, (int)batch, threads);
                                }
                                if (threads == 1) {
                                    first = y;
                                    for (float f : y) {
                                        uint32_t bits;
                                        std::memcpy(&bits, &f, sizeof(bits));
                                        hash = (hash ^ bits) * 1099511628211ull;
                                    }
                                }
                            }
                        }
                if (packed_buf)
                    ggml_backend_buffer_free(packed_buf);
                if (packed_ctx)
                    ggml_free(packed_ctx);
                ggml_backend_buffer_free(plain_buf);
                ggml_free(g);
            }
        std::printf("%s: %d cases so far, results %016llx\n", ggml_type_name(type), cases, (unsigned long long)hash);
    }
    if (!cases)
        std::puts("skipped: no AMX kernels on this CPU or in this build");
    ggml_backend_free(cpu);
    return failures != 0;
}
