// The ggml CPU kernels CrispASR patches for speed, against their definitions: matrix products whose row count is
// not a multiple of 4, transposed copies, im2col, sin/cos, and the transposed convolution with several threads.
#include <catch2/catch_test_macros.hpp>

#include "core/ggml_cpu_backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

struct Graph {
    ggml_context* g = ggml_init({(size_t)32 << 20, nullptr, false});
    std::mt19937 rng{11};
    ~Graph() { ggml_free(g); }

    ggml_tensor* random(ggml_type type, int64_t a, int64_t b, int64_t c = 1, int64_t d = 1) {
        ggml_tensor* t = ggml_new_tensor_4d(g, type, a, b, c, d);
        std::normal_distribution<float> nd;
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            const float v = nd(rng);
            if (type == GGML_TYPE_F16)
                ((ggml_fp16_t*)t->data)[i] = ggml_fp32_to_fp16(v);
            else
                ((float*)t->data)[i] = v;
        }
        return t;
    }
    ggml_tensor* run(ggml_tensor* y, int threads) {
        ggml_cgraph* gf = ggml_new_graph(g);
        ggml_build_forward_expand(gf, y);
        REQUIRE(core_cpu_backend::compute(g, gf, threads) == GGML_STATUS_SUCCESS);
        return y;
    }
};

float at(const ggml_tensor* t, int64_t i) {
    return t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t*)t->data)[i]) : ((const float*)t->data)[i];
}

} // namespace

TEST_CASE("ggml CPU: matrix product with any number of rows", "[unit][ggml-ops]") {
    for (const ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (const int threads : {1, 3, 4}) {
            for (int64_t m = 1; m <= 37; m++) {
                for (const int64_t n : {1, 3, 7, 26}) {
                    Graph G;
                    const int64_t k = 41 + m % 3; // with a rest for every vector width
                    ggml_tensor* a = G.random(type, k, m, 2);
                    ggml_tensor* b = G.random(GGML_TYPE_F32, k, n, 2);
                    ggml_tensor* y = G.run(ggml_mul_mat(G.g, a, b), threads);
                    double worst = 0;
                    for (int64_t q = 0; q < 2; q++)
                        for (int64_t j = 0; j < n; j++)
                            for (int64_t i = 0; i < m; i++) {
                                double sum = 0, mag = 0;
                                for (int64_t l = 0; l < k; l++) {
                                    const double v = (double)at(a, (q * m + i) * k + l) * at(b, (q * n + j) * k + l);
                                    sum += v;
                                    mag += std::fabs(v);
                                }
                                worst = std::max(worst, std::fabs(sum - at(y, (q * n + j) * m + i)) / mag);
                            }
                    CAPTURE(ggml_type_name(type), threads, m, n);
                    REQUIRE(worst < 1e-6);
                }
            }
        }
    }
}

TEST_CASE("ggml CPU: quantized product with many columns is the one with each column alone", "[unit][ggml-ops]") {
    for (const ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
                                 GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S}) {
        const int64_t k = ggml_blck_size(type) * (ggml_blck_size(type) == 32 ? 3 : 2);
        for (const int threads : {1, 3, 4}) {
            for (const int64_t m : {31, 33, 64, 129, 143}) {
                if (k > 96 && (threads == 3 || (m != 33 && m != 143)))
                    continue;                          // the larger blocks take longer
                for (const int64_t n : {8, 13, 259}) { // 259: more than one group of columns
                    Graph G;
                    ggml_tensor* f = G.random(GGML_TYPE_F32, k, m * 2);
                    ggml_tensor* a = ggml_new_tensor_3d(G.g, type, k, m, 2);
                    ggml_quantize_chunk(type, (const float*)f->data, a->data, 0, m * 2, k, nullptr);
                    ggml_tensor* b = G.random(GGML_TYPE_F32, k, n, 2);
                    ggml_tensor* y = G.run(ggml_mul_mat(G.g, a, b), threads);
                    // the reference splits off every column
                    ggml_cgraph* gf = ggml_new_graph(G.g);
                    std::vector<ggml_tensor*> alone;
                    for (int64_t q = 0; q < 2; q++)
                        for (int64_t j = 0; j < n; j += n > 100 ? 29 : 1) {
                            ggml_tensor* w = ggml_view_2d(G.g, a, k, m, a->nb[1], q * a->nb[2]);
                            ggml_tensor* x = ggml_view_2d(G.g, b, k, 1, b->nb[1], (q * n + j) * b->nb[1]);
                            alone.push_back(ggml_mul_mat(G.g, w, x));
                            ggml_build_forward_expand(gf, alone.back());
                        }
                    REQUIRE(core_cpu_backend::compute(G.g, gf, threads) == GGML_STATUS_SUCCESS);
                    double worst = 0;
                    size_t at_col = 0;
                    for (int64_t q = 0; q < 2; q++)
                        for (int64_t j = 0; j < n; j += n > 100 ? 29 : 1, at_col++)
                            for (int64_t i = 0; i < m; i++)
                                worst = std::max(worst,
                                                 (double)std::fabs(at(y, (q * n + j) * m + i) - at(alone[at_col], i)));
                    CAPTURE(ggml_type_name(type), threads, m, n, worst);
                    REQUIRE(worst < 1e-4); // the products are of the size of sqrt(k)
                }
            }
        }
    }
}

TEST_CASE("ggml CPU: q8_K conversion equals its definition", "[unit][ggml-ops]") {
    const auto convert = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    struct Block { // block_q8_K
        float d;
        int8_t qs[256];
        int16_t bsums[16];
    };
    REQUIRE(sizeof(Block) == ggml_type_size(GGML_TYPE_Q8_K));
    std::mt19937 rng{5};
    std::normal_distribution<float> nd;
    std::uniform_int_distribution<int> level(-254, 254);
    for (int kind = 0; kind < 7; kind++) {
        for (int round = 0; round < 40; round++) {
            std::vector<float> x(2 * 256);
            for (size_t i = 0; i < x.size(); i++)
                x[i] = kind == 0   ? nd(rng)
                       : kind == 1 ? (float)level(rng) / 2 // halves, for the direction of rounding
                       : kind == 2 ? 0.0f
                       : kind == 3 ? (level(rng) > 0 ? 3.0f : -3.0f) // the first of equal values counts
                       : kind == 4 ? -std::fabs(nd(rng)) * 1e-20f
                       : kind == 5 ? ((int)i == 7 * round ? -5.0f : 0.0f)
                                   : nd(rng) * 1e20f;
            if (kind == 1)
                x[100] = x[300] = 127; // keeps the halves
            Block out[2];
            convert(x.data(), out, 512);
            for (int b = 0; b < 2; b++) {
                const float* v = x.data() + 256 * b;
                float top = 0;
                for (int i = 0; i < 256; i++)
                    if (std::fabs(v[i]) > std::fabs(top))
                        top = v[i];
                const float scale = top != 0 ? -127.f / top : 0.f;
                bool same = out[b].d == (top != 0 ? 1 / scale : 0.f);
                for (int g = 0; g < 16; g++) {
                    int sum = 0;
                    for (int i = 16 * g; i < 16 * g + 16; i++) {
                        const int q = (int)std::nearbyint(scale * v[i]); // halves to even
                        same &= out[b].qs[i] == q;
                        sum += q;
                    }
                    same &= top == 0 || out[b].bsums[g] == sum;
                }
                CAPTURE(kind, round, b);
                REQUIRE(same);
            }
        }
    }
}

TEST_CASE("ggml CPU: transposed and permuted copies", "[unit][ggml-ops]") {
    for (const ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        const size_t size = ggml_type_size(type);
        for (const int threads : {1, 3, 4}) {
            for (const auto& s :
                 {std::vector<int64_t>{1, 40, 1, 1}, {40, 1, 1, 1}, {17, 33, 2, 3}, {16, 48, 1, 1}, {3, 2, 5, 2}}) {
                Graph G;
                ggml_tensor* x = G.random(type, s[0], s[1], s[2], s[3]);
                ggml_tensor* t = G.run(ggml_cont(G.g, ggml_transpose(G.g, x)), threads);
                ggml_tensor* p = G.run(ggml_cont(G.g, ggml_permute(G.g, x, 2, 0, 3, 1)), threads);
                bool same = true;
                for (int64_t d = 0; d < s[3]; d++)
                    for (int64_t c = 0; c < s[2]; c++)
                        for (int64_t b = 0; b < s[1]; b++)
                            for (int64_t a = 0; a < s[0]; a++) {
                                const char* v =
                                    (const char*)x->data + a * x->nb[0] + b * x->nb[1] + c * x->nb[2] + d * x->nb[3];
                                same &= !std::memcmp(
                                    v, (const char*)t->data + b * t->nb[0] + a * t->nb[1] + c * t->nb[2] + d * t->nb[3],
                                    size);
                                same &= !std::memcmp(
                                    v, (const char*)p->data + b * p->nb[0] + d * p->nb[1] + a * p->nb[2] + c * p->nb[3],
                                    size);
                            }
                CAPTURE(ggml_type_name(type), threads, s[0], s[1]);
                REQUIRE(same);
            }
        }
    }
}

TEST_CASE("ggml CPU: im2col, also where the kernel leaves the input", "[unit][ggml-ops]") {
    struct Case {
        int k, w, stride, pad, dil;
    };
    for (const int threads : {1, 3, 4}) {
        for (const Case& c : {Case{7, 50, 1, 3, 1},
                              {3, 50, 1, 9, 9},
                              {4, 7, 2, 3, 1},
                              {9, 4, 1, 12, 3},
                              {3, 2, 2, 7, 1},
                              {5, 30, 3, 0, 2}}) {
            for (const bool two_d : {false, true}) {
                Graph G;
                const int IC = 3, N = 2, H = two_d ? c.w + 1 : 1, KH = two_d ? c.k + 1 : 1;
                ggml_tensor* kernel =
                    two_d ? G.random(GGML_TYPE_F32, c.k, KH, IC, 2) : G.random(GGML_TYPE_F32, c.k, IC, 2);
                ggml_tensor* x = two_d ? G.random(GGML_TYPE_F32, c.w, H, IC, N) : G.random(GGML_TYPE_F32, c.w, IC, N);
                ggml_tensor* y = G.run(ggml_im2col(G.g, kernel, x, c.stride, two_d ? c.stride : 0, c.pad,
                                                   two_d ? c.pad : 0, c.dil, two_d ? c.dil : 0, two_d, GGML_TYPE_F32),
                                       threads);
                const int64_t OW = y->ne[1], OH = two_d ? y->ne[2] : 1;
                bool same = true;
                int64_t at_out = 0;
                for (int n = 0; n < N; n++)
                    for (int64_t oh = 0; oh < OH; oh++)
                        for (int64_t ow = 0; ow < OW; ow++)
                            for (int ic = 0; ic < IC; ic++)
                                for (int kh = 0; kh < KH; kh++)
                                    for (int kw = 0; kw < c.k; kw++, at_out++) {
                                        const int64_t ix = ow * c.stride + kw * c.dil - c.pad;
                                        const int64_t iy = two_d ? oh * c.stride + kh * c.dil - c.pad : 0;
                                        const bool in = ix >= 0 && ix < c.w && iy >= 0 && iy < H;
                                        same &=
                                            at(y, at_out) == (in ? at(x, ((n * IC + ic) * H + iy) * c.w + ix) : 0.0f);
                                    }
                CAPTURE(threads, c.k, c.w, c.stride, c.pad, c.dil, two_d);
                REQUIRE(at_out == ggml_nelements(y));
                REQUIRE(same);
            }
        }
    }
}

TEST_CASE("ggml CPU: sin and cos over the whole range", "[unit][ggml-ops]") {
    Graph G;
    const int n = 200003;
    ggml_tensor* x = ggml_new_tensor_1d(G.g, GGML_TYPE_F32, n);
    float* p = (float*)x->data;
    std::uniform_real_distribution<float> e(-20.0f, 17.0f);
    for (int i = 0; i < n; i++)
        p[i] = (i % 2 ? 1.0f : -1.0f) * std::exp2(e(G.rng));
    for (int i = 0; i < 20000; i++)
        p[1000 + i] = (float)(i * 1.5707963267948966); // the zeros of both
    const float inf = std::numeric_limits<float>::infinity();
    p[0] = 0.0f, p[1] = -0.0f, p[2] = 1e30f, p[40] = inf, p[41] = std::nanf(""), p[42] = 1.0f;
    ggml_tensor* s = G.run(ggml_sin(G.g, x), 4);
    ggml_tensor* c = G.run(ggml_cos(G.g, x), 4);
    double worst = 0;
    for (int i = 0; i < n; i++) {
        if (i == 40 || i == 41)
            continue;
        for (const bool is_cos : {false, true}) {
            const double want = is_cos ? std::cos((double)p[i]) : std::sin((double)p[i]);
            const float w = std::fabs((float)want);
            worst = std::max(worst, std::fabs(at(is_cos ? c : s, i) - want) / (std::nextafter(w, inf) - w));
        }
    }
    CAPTURE(worst);
    REQUIRE(worst < 1.0); // units in the last place
    REQUIRE(std::signbit(at(s, 1)));
    REQUIRE((std::isnan(at(s, 40)) && std::isnan(at(c, 40)) && std::isnan(at(s, 41)) && std::isnan(at(c, 41))));
    REQUIRE(at(s, 42) == (float)std::sin(1.0));
}

TEST_CASE("ggml CPU: transposed convolution does not depend on the threads", "[unit][ggml-ops]") {
    for (const ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        const int K = 6, OC = 5, IC = 7, T = 11, stride = 3;
        Graph G;
        ggml_tensor* w = G.random(type, K, OC, IC);
        ggml_tensor* x = G.random(GGML_TYPE_F32, T, IC);
        std::vector<double> want((size_t)((T - 1) * stride + K) * OC, 0.0);
        const int L = (T - 1) * stride + K;
        for (int o = 0; o < OC; o++)
            for (int i = 0; i < IC; i++)
                for (int t = 0; t < T; t++)
                    for (int k = 0; k < K; k++)
                        want[(size_t)o * L + t * stride + k] += (double)at(w, (i * OC + o) * K + k) * at(x, i * T + t);
        for (const int threads : {1, 2, 4, 8}) {
            ggml_tensor* y = G.run(ggml_conv_transpose_1d(G.g, w, x, stride, 0, 1), threads);
            REQUIRE(ggml_nelements(y) == (int64_t)want.size());
            double worst = 0;
            for (size_t i = 0; i < want.size(); i++)
                worst = std::max(worst, std::fabs(at(y, (int64_t)i) - want[i]));
            CAPTURE(ggml_type_name(type), threads, worst);
            REQUIRE(worst < (type == GGML_TYPE_F16 ? 2e-2 : 1e-5)); // F16 weights: the input is rounded to F16 too
        }
    }
}
