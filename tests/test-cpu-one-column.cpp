// Products of a large matrix with a few columns read the weights ahead (GGML_CPU_PREFETCH). The same bits as for a few
// rows, which are too small for that, in ggml's plain and packed layouts.
#include "core/ggml_cpu_backend.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kIn = 768;

// `weights` times the columns `x`, all results of a row in turn; empty if `buft` does not take them.
std::vector<float> product(ggml_backend_t cpu, ggml_backend_buffer_type_t buft, ggml_type type, const uint8_t* weights,
                           int64_t rows, const std::vector<float>& x) {
    ggml_context* w = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
    ggml_context* g = ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* a = ggml_new_tensor_2d(w, type, kIn, rows);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(w, buft);
    const int64_t cols = (int64_t)x.size() / kIn;
    ggml_tensor* b = ggml_new_tensor_2d(g, GGML_TYPE_F32, kIn, cols);
    ggml_tensor* out = ggml_mul_mat(g, a, b);
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, cpu);
    std::vector<float> y;
    if (ggml_backend_supports_op(cpu, out)) {
        ggml_backend_tensor_set(a, weights, 0, ggml_nbytes(a));
        ggml_backend_tensor_set(b, x.data(), 0, ggml_nbytes(b));
        y.assign((size_t)(rows * cols), NAN);
        if (ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS)
            for (int64_t r = 0; r < rows; r++)
                for (int64_t c = 0; c < cols; c++)
                    y[(size_t)(r * cols + c)] = ((const float*)out->data)[c * rows + r];
    }
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(wbuf);
    ggml_free(g);
    ggml_free(w);
    return y;
}

ggml_backend_buffer_type_t packed_type(ggml_backend_t cpu) {
    ggml_backend_dev_t dev = ggml_backend_get_device(cpu);
    auto fn = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                                                                                    "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t* b = fn ? fn(dev) : nullptr; b && *b; b++)
        if (!std::strcmp(ggml_backend_buft_name(*b), "CPU_REPACK"))
            return *b;
    return nullptr;
}

} // namespace

int main() {
    // one message per packed matrix otherwise
    ggml_log_set(
        [](ggml_log_level level, const char* text, void*) {
            if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR)
                std::fputs(text, stderr);
        },
        nullptr);
    ggml_backend_t cpu = core_cpu_backend::init();
    if (!cpu)
        return 1;
    ggml_backend_buffer_type_t plain = ggml_backend_get_default_buffer_type(cpu), packed = packed_type(cpu);
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    int bad = 0, done = 0;
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                           GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (int64_t rows : {8, 512, 1021, 2048}) {
            std::vector<float> f((size_t)(kIn * rows)), all((size_t)(kIn * 7));
            for (float& v : f)
                v = dist(rng);
            for (float& v : all)
                v = dist(rng);
            const size_t row = ggml_row_size(type, kIn);
            std::vector<uint8_t> q(row * (size_t)rows);
            if (type == GGML_TYPE_F32)
                std::memcpy(q.data(), f.data(), q.size());
            else
                ggml_quantize_chunk(type, f.data(), q.data(), 0, rows, kIn, nullptr);
            for (const auto& [threads, cols] : {std::pair{1, 1}, {3, 1}, {1, 2}, {3, 3}, {1, 5}, {3, 7}}) {
                const std::vector<float> x(all.begin(), all.begin() + kIn * cols);
                ggml_backend_cpu_set_n_threads(cpu, threads);
                const auto check = [&, threads = threads, cols = cols](const char* name,
                                                                       ggml_backend_buffer_type_t buft, int64_t group) {
                    const std::vector<float> y = product(cpu, buft, type, q.data(), rows, x);
                    if (y.empty())
                        return;
                    std::vector<float> want;
                    for (int64_t r = 0; r < rows; r += group) {
                        const int64_t n = std::min(group, rows - r);
                        const auto part = product(cpu, buft, type, q.data() + (size_t)r * row, n, x);
                        want.insert(want.end(), part.begin(), part.end());
                    }
                    done++;
                    if (want.size() != y.size() || std::memcmp(want.data(), y.data(), y.size() * sizeof(float))) {
                        std::fprintf(stderr, "%s %s, %d rows, %d columns, %d threads: other bits\n", name,
                                     ggml_type_name(type), (int)rows, cols, threads);
                        bad++;
                    }
                };
                // other kernels take over from a few rows and columns on
                check("plain", plain, cols == 1 ? 1 : 64);
                // packed layouts interleave 4 to 16 rows
                if (packed && type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && rows % 16 == 0)
                    check("packed", packed, 16);
            }
        }
    }
    ggml_backend_free(cpu);
    std::printf("cpu-one-column: %d products, %d differ\n", done, bad);
    return bad || done == 0;
}
