// Compares src/wasm_matmul.cpp with ggml's own products of a row and a column,
// for every remainder of the kernel's tiles, and through a ggml graph.
//   node test-wasm-matmul.js        all checks
//   node test-wasm-matmul.js bench  time per size, ggml and this kernel
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "llamafile/sgemm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" void ggml_vec_dot_q8_0_q8_0(int n, float* s, size_t bs, const void* x, size_t bx, const void* y, size_t by,
                                       int nrc);
extern "C" void ggml_vec_dot_f32(int n, float* s, size_t bs, const float* x, size_t bx, const float* y, size_t by,
                                 int nrc);

namespace {

uint32_t state = 1;
float random_value() {
    state = state * 1103515245u + 12345u;
    return float((state >> 8) & 0xffff) / 32768.0f - 1.0f;
}

// A matrix of rows with some room between them.
struct matrix {
    ggml_type type;
    int64_t rows, k, stride; // stride in elements of the type (blocks for Q8_0)
    std::vector<uint8_t> data;

    matrix(ggml_type type, int64_t rows, int64_t k, int64_t room) : type(type), rows(rows), k(k) {
        stride = k / ggml_blck_size(type) + room;
        const size_t row_bytes = stride * ggml_type_size(type);
        data.resize(rows * row_bytes);
        std::vector<float> values(k);
        for (int64_t r = 0; r < rows; r++) {
            for (float& v : values)
                v = random_value();
            if (type == GGML_TYPE_F32) {
                std::memcpy(data.data() + r * row_bytes, values.data(), k * sizeof(float));
            } else {
                ggml_quantize_chunk(type, values.data(), data.data() + r * row_bytes, 0, 1, k, nullptr);
            }
        }
    }
    const void* row(int64_t r) const { return data.data() + r * stride * ggml_type_size(type); }
};

void reference(const matrix& a, const matrix& b, std::vector<float>& c, int64_t ldc) {
    for (int64_t j = 0; j < b.rows; j++) {
        for (int64_t i = 0; i < a.rows; i++) {
            float* to = &c[j * ldc + i];
            if (a.type == GGML_TYPE_F32) {
                ggml_vec_dot_f32((int)a.k, to, 0, (const float*)a.row(i), 0, (const float*)b.row(j), 0, 1);
            } else {
                ggml_vec_dot_q8_0_q8_0((int)a.k, to, 0, a.row(i), 0, b.row(j), 0, 1);
            }
        }
    }
}

bool kernel(const matrix& a, const matrix& b, std::vector<float>& c, int64_t ldc, int threads) {
    bool taken = true;
    for (int ith = 0; ith < threads; ith++) {
        ggml_compute_params params = {};
        params.ith = ith;
        params.nth = threads;
        taken &= llamafile_sgemm(&params, a.rows, b.rows, a.k / ggml_blck_size(a.type), a.row(0), a.stride, b.row(0),
                                 b.stride, c.data(), ldc, a.type, b.type, GGML_TYPE_F32);
    }
    return taken;
}

int sizes() {
    int failed = 0, count = 0;
    double worst = 0;
    const int64_t q8_lengths[] = {32, 64, 96, 384};
    const int64_t f32_lengths[] = {1, 2, 3, 4, 5, 7, 8, 31, 64, 65};
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_F32}) {
        std::vector<int64_t> lengths(std::begin(q8_lengths), std::end(q8_lengths));
        if (type == GGML_TYPE_F32)
            lengths.assign(std::begin(f32_lengths), std::end(f32_lengths));
        for (int64_t k : lengths) {
            for (int64_t m = 1; m <= 13; m++) {
                for (int64_t n = 1; n <= 9; n++) {
                    for (int threads : {1, 2, 3, 5}) {
                        const matrix a(type, m, k, 2), b(type, n, k, 1);
                        const int64_t ldc = m + 3;
                        const float untouched = 12345.0f;
                        std::vector<float> want(ldc * n, untouched), got(ldc * n, untouched);
                        reference(a, b, want, ldc);
                        bool good = kernel(a, b, got, ldc, threads);
                        for (size_t i = 0; i < want.size(); i++) {
                            const double error = std::fabs((double)want[i] - got[i]);
                            // The order of the additions differs, nothing else.
                            const double limit = 4e-7 * (double)k;
                            if (want[i] == untouched ? got[i] != untouched : !(error <= limit))
                                good = false;
                            worst = std::max(worst, error);
                        }
                        count++;
                        if (!good && failed++ < 10) {
                            printf("FAILED %s m=%d n=%d k=%d threads=%d\n", ggml_type_name(type), (int)m, (int)n,
                                   (int)k, threads);
                        }
                    }
                }
            }
        }
    }
    printf("%d sizes, %d failed, largest difference %.2g\n", count, failed, worst);
    return failed;
}

// The same memory with other weights must give other results: nothing may be
// remembered from the first call.
int reused_memory() {
    matrix a(GGML_TYPE_Q8_0, 8, 64, 0);
    const matrix b(GGML_TYPE_Q8_0, 4, 64, 0), other(GGML_TYPE_Q8_0, 8, 64, 0);
    std::vector<float> want(32), got(32);
    kernel(a, b, got, 8, 1);
    std::memcpy(a.data.data(), other.data.data(), a.data.size());
    kernel(a, b, got, 8, 1);
    reference(other, b, want, 8);
    double worst = 0;
    for (int i = 0; i < 32; i++)
        worst = std::max(worst, std::fabs((double)want[i] - got[i]));
    printf("reused memory: largest difference %.2g\n", worst);
    return worst > 1e-4;
}

// Q8_0 weights with F32 input, broadcast over a third dimension.
int graph() {
    ggml_init_params init = {16 * 1024 * 1024, nullptr, false};
    ggml_context* ctx = ggml_init(init);
    ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 96, 11);
    ggml_tensor* b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 96, 7, 3);
    const matrix weights(GGML_TYPE_Q8_0, 11, 96, 0);
    std::memcpy(a->data, weights.data.data(), weights.data.size());
    for (int i = 0; i < 96 * 7 * 3; i++)
        ((float*)b->data)[i] = random_value();
    ggml_tensor* c = ggml_mul_mat(ctx, a, b);
    ggml_cgraph* g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, c);
    ggml_graph_compute_with_ctx(ctx, g, 1);
    double worst = 0;
    std::vector<uint8_t> quantized(ggml_row_size(GGML_TYPE_Q8_0, 96));
    for (int j = 0; j < 21; j++) {
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float((float*)b->data + j * 96, quantized.data(), 96);
        for (int i = 0; i < 11; i++) {
            float want;
            ggml_vec_dot_q8_0_q8_0(96, &want, 0, weights.row(i), 0, quantized.data(), 0, 1);
            worst = std::max(worst, std::fabs((double)want - ((float*)c->data)[j * 11 + i]));
        }
    }
    ggml_free(ctx);
    printf("graph: largest difference %.2g\n", worst);
    return worst > 1e-4;
}

template <typename F> double best_of(const F& work, double products) {
    using clock = std::chrono::steady_clock;
    const int repeats = 1 + (int)(3e7 / products);
    double best = 1e30;
    for (int round = 0; round < 9; round++) {
        const auto start = clock::now();
        for (int i = 0; i < repeats; i++)
            work();
        const std::chrono::duration<double, std::nano> took = clock::now() - start;
        best = std::min(best, took.count() / repeats);
    }
    return best / products * 1000;
}

void bench() {
    const int64_t q8[][3] = {{384, 64, 384}, {1536, 64, 384}, {384, 32, 1536}, {512, 1, 512},
                             {2048, 2, 512}, {512, 2, 2048},  {512, 3, 512},   {512, 30, 512}};
    const int64_t f32[][3] = {{64, 64, 32}, {32, 64, 64}, {512, 512, 32}, {256, 256, 256}};
    printf("ps per product   rows columns length     ggml   kernel\n");
    const auto line = [](ggml_type type, const int64_t* d) {
        const matrix a(type, d[0], d[2], 0), b(type, d[1], d[2], 0);
        std::vector<float> c(d[0] * d[1]);
        const double products = (double)d[0] * d[1] * d[2];
        const double before = best_of([&] { reference(a, b, c, d[0]); }, products);
        const double after = best_of([&] { kernel(a, b, c, d[0], 1); }, products);
        printf("%-14s %6d %7d %6d %8.0f %8.0f  %.2fx\n", ggml_type_name(type), (int)d[0], (int)d[1], (int)d[2], before,
               after, before / after);
    };
    for (const auto& d : q8)
        line(GGML_TYPE_Q8_0, d);
    for (const auto& d : f32)
        line(GGML_TYPE_F32, d);
}

} // namespace

int main(int argc, char** argv) {
    ggml_cpu_init();
    const matrix a(GGML_TYPE_Q8_0, 4, 32, 0);
    std::vector<float> c(16);
    // The gate is read once, so its two states need two processes.
    if (argc > 1 && !std::strcmp(argv[1], "off")) {
        const bool taken = kernel(a, a, c, 4, 1);
        printf("off: %s\n", taken ? "FAILED, the kernel still ran" : "ggml goes its own way");
        return taken;
    }
    setenv("CRISPASR_WASM_MATMUL", "1", 1);
    if (argc > 1 && !std::strcmp(argv[1], "bench")) {
        bench();
        return 0;
    }
    return sizes() + reused_memory() + graph() ? 1 : 0;
}
