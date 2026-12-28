// Softmax, argmax, RMS norm, exp, sigmoid, GLU and flash attention on the CPU against plain loops, at lengths
// around the vector and tile sizes. A maximum that is missed at the end of a row, or a key column that is packed wrongly, shows here.
#include "core/ggml_cpu_backend.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

namespace {

int failures = 0, cases = 0;

void check(bool ok, const char* what, int a, int b, int c) {
    ++cases;
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s (%d, %d, %d)\n", what, a, b, c);
    }
}

std::vector<float> noise(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist;
    std::vector<float> v(n);
    for (float& f : v)
        f = dist(rng);
    return v;
}

struct input {
    ggml_tensor* t;
    const std::vector<float>* values;
};

// Builds the graph in a fresh context, uploads the inputs (as F16 where the tensor is F16), returns the output bytes.
std::vector<uint8_t> run(ggml_backend_t cpu, const std::function<ggml_tensor*(ggml_context*, std::vector<input>&)>& f) {
    ggml_context* g = ggml_init({32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true});
    std::vector<input> in;
    ggml_tensor* out = f(g, in);
    ggml_cgraph* gf = ggml_new_graph_custom(g, 32, false);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, cpu);
    for (const input& i : in) {
        if (i.t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(i.values->size());
            ggml_fp32_to_fp16_row(i.values->data(), h.data(), (int64_t)h.size());
            ggml_backend_tensor_set(i.t, h.data(), 0, ggml_nbytes(i.t));
        } else {
            ggml_backend_tensor_set(i.t, i.values->data(), 0, ggml_nbytes(i.t));
        }
    }
    std::vector<uint8_t> y(ggml_nbytes(out));
    if (ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS)
        ggml_backend_tensor_get(out, y.data(), 0, y.size());
    ggml_backend_buffer_free(buf);
    ggml_free(g);
    return y;
}

void rows(ggml_backend_t cpu, int n) {
    const int m = 3;
    std::vector<float> x = noise((size_t)n * m, 100 + n);
    // the largest value last in the first row, first in the second, twice in the third
    x[n - 1] = 9;
    x[n] = 9;
    x[2 * n + n / 3] = x[2 * n + n / 2] = 9;
    const auto graph = [&](auto op) {
        return run(cpu, [&](ggml_context* g, std::vector<input>& in) {
            in.push_back({ggml_new_tensor_2d(g, GGML_TYPE_F32, n, m), &x});
            return op(g, in[0].t);
        });
    };
    const auto soft = graph([](ggml_context* g, ggml_tensor* t) { return ggml_soft_max(g, t); });
    const auto rms = graph([](ggml_context* g, ggml_tensor* t) { return ggml_rms_norm(g, t, 1e-6f); });
    const auto arg = graph([](ggml_context* g, ggml_tensor* t) { return ggml_argmax(g, t); });
    for (int r = 0; r < m; r++) {
        const float* row = x.data() + (size_t)r * n;
        double sum = 0, squares = 0;
        for (int i = 0; i < n; i++) {
            sum += std::exp((double)row[i] - 9);
            squares += (double)row[i] * row[i];
        }
        bool soft_ok = true, rms_ok = true;
        for (int i = 0; i < n; i++) {
            const double p = std::exp((double)row[i] - 9) / sum, y = row[i] / std::sqrt(squares / n + 1e-6);
            soft_ok &= std::fabs(((const float*)soft.data())[(size_t)r * n + i] - p) <= 2e-6 * p + 1e-9;
            rms_ok &= std::fabs(((const float*)rms.data())[(size_t)r * n + i] - y) <= 5e-7 * std::fabs(y);
        }
        const int expected[] = {n - 1, 0, n / 2}; // the last of several maxima
        check(soft_ok, "softmax", n, r, 0);
        check(rms_ok, "rms norm", n, r, 0);
        check(((const int32_t*)arg.data())[r] == expected[r], "argmax", n, r, ((const int32_t*)arg.data())[r]);
    }
}

// One rounding step each for exp, the sum, the quotient and the product. On x86 with glibc the bits are equal, except
// that ggml's threads take denormal numbers for zero there.
bool close(float a, float b) {
#if defined(__x86_64__) || defined(_M_X64)
    if (a == 0 && std::fabs(b) < FLT_MIN)
        return true;
#endif
    return a == b || (std::isnan(a) && std::isnan(b)) || std::fabs(a - b) <= 4 * FLT_EPSILON * std::fabs(b);
}

void exponentials(ggml_backend_t cpu, int n) {
    // two halves for the GLU; the second one is the gate
    std::vector<float> x = noise((size_t)n * 2, 300 + n);
    const float special[] = {0.0f,     -0.0f,  88.7f,  88.8f,   104.0f, 105.0f,    1e30f,
                             INFINITY, -80.0f, -87.4f, -104.0f, -1e30f, -INFINITY, NAN};
    for (size_t i = 0; i < x.size(); i++)
        x[i] = i % 3 ? x[i] * 20 : special[(i / 3) % 14];
    for (int i = 0; i < n; i++)
        x[i] = 0.1f * (float)i - 3; // the gated half stays finite
    // Debug builds of ggml abort when a GLU gives NaN or infinity
    std::vector<float> x_glu = x;
    for (float& v : x_glu)
        v = std::isnan(v) ? 1.0f : v;
    const auto graph = [&](const std::vector<float>& values, auto op) {
        return run(cpu, [&](ggml_context* g, std::vector<input>& in) {
            in.push_back({ggml_new_tensor_1d(g, GGML_TYPE_F32, 2 * n), &values});
            return op(g, in[0].t);
        });
    };
    const auto e = graph(x, [](ggml_context* g, ggml_tensor* t) { return ggml_exp(g, t); });
    const auto s = graph(x, [](ggml_context* g, ggml_tensor* t) { return ggml_sigmoid(g, t); });
    const auto u = graph(x_glu, [](ggml_context* g, ggml_tensor* t) { return ggml_siglu_swapped(g, t); });
    bool e_ok = true, s_ok = true, u_ok = true;
    for (int i = 0; i < 2 * n; i++) {
        e_ok &= close(((const float*)e.data())[i], expf(x[i]));
        s_ok &= close(((const float*)s.data())[i], 1.0f / (1.0f + expf(-x[i])));
    }
    for (int i = 0; i < n; i++) {
        const float y = ((const float*)u.data())[i], gate = 1.0f / (1.0f + expf(-x_glu[n + i]));
        u_ok &= close(y, gate * x_glu[i]) || (y == 0 && close(0, gate)); // a gate that counts as zero
    }
    check(e_ok, "exp", n, 0, 0);
    check(s_ok, "sigmoid", n, 0, 0);
    check(u_ok, "glu", n, 0, 0);
}

// n rows of n values, the largest one at every position once
void every_position(ggml_backend_t cpu, int n) {
    std::vector<float> x = noise((size_t)n * n, 200 + n);
    for (int r = 0; r < n; r++)
        x[(size_t)r * n + r] = 9;
    const auto graph = [&](auto op) {
        return run(cpu, [&](ggml_context* g, std::vector<input>& in) {
            in.push_back({ggml_new_tensor_2d(g, GGML_TYPE_F32, n, n), &x});
            return op(g, in[0].t);
        });
    };
    const auto arg = graph([](ggml_context* g, ggml_tensor* t) { return ggml_argmax(g, t); });
    // times 20: exp(180) overflows unless the row's maximum is subtracted first
    const auto soft = graph([](ggml_context* g, ggml_tensor* t) { return ggml_soft_max_ext(g, t, nullptr, 20, 0); });
    for (int r = 0; r < n; r++) {
        check(((const int32_t*)arg.data())[r] == r, "argmax position", n, r, ((const int32_t*)arg.data())[r]);
        check(((const float*)soft.data())[(size_t)r * n + r] > 0.999f, "softmax position", n, r, 0);
    }
}

void attention(ggml_backend_t cpu, ggml_type type, int d, int n_q, int n_kv, bool masked) {
    const int heads = 2;
    const auto q = noise((size_t)d * heads * n_q, 1), k = noise((size_t)d * heads * n_kv, 2),
               v = noise((size_t)d * heads * n_kv, 3);
    std::vector<float> mask((size_t)n_kv * n_q);
    for (int i = 0; i < n_q; i++)
        for (int j = 0; j < n_kv; j++)
            mask[(size_t)i * n_kv + j] = masked && j > i + n_kv / 2 ? -INFINITY : 0.0f;
    const float scale = 1.0f / std::sqrt((float)d);
    const auto bytes = run(cpu, [&](ggml_context* g, std::vector<input>& in) {
        in.push_back({ggml_new_tensor_3d(g, GGML_TYPE_F32, d, heads, n_q), &q});
        in.push_back({ggml_new_tensor_3d(g, type, d, heads, n_kv), &k});
        in.push_back({ggml_new_tensor_3d(g, type, d, heads, n_kv), &v});
        if (masked)
            in.push_back({ggml_new_tensor_2d(g, GGML_TYPE_F16, n_kv, n_q), &mask});
        const auto rows_of = [&](int i) { return ggml_permute(g, in[i].t, 0, 2, 1, 3); };
        return ggml_flash_attn_ext(g, rows_of(0), rows_of(1), rows_of(2), masked ? in[3].t : nullptr, scale, 0, 0);
    });
    const float* y = (const float*)bytes.data();
    bool ok = true;
    std::vector<double> w((size_t)n_kv);
    for (int h = 0; h < heads; h++)
        for (int i = 0; i < n_q; i++) {
            double top = -INFINITY, sum = 0;
            for (int j = 0; j < n_kv; j++) {
                w[j] = 0;
                for (int c = 0; c < d; c++)
                    w[j] += (double)q[((size_t)i * heads + h) * d + c] * k[((size_t)j * heads + h) * d + c];
                w[j] = w[j] * scale + mask[(size_t)i * n_kv + j];
                top = std::max(top, w[j]);
            }
            for (double& a : w)
                sum += a = std::exp(a - top);
            for (int c = 0; c < d; c++) {
                double e = 0;
                for (int j = 0; j < n_kv; j++)
                    e += w[j] / sum * v[((size_t)j * heads + h) * d + c];
                // half precision keeps 11 bits of the keys and values
                ok &= std::fabs(y[((size_t)i * heads + h) * d + c] - e) <= (type == GGML_TYPE_F16 ? 4e-3 : 1e-5);
            }
        }
    check(ok, type == GGML_TYPE_F16 ? "attention f16" : "attention f32", d, n_q, n_kv);
}

} // namespace

int main() {
    ggml_backend_t cpu = core_cpu_backend::init();
    core_cpu_backend::set_n_threads(cpu, 2);
    for (int n : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 80, 100, 127, 129, 1000})
        rows(cpu, n), exponentials(cpu, n);
    for (int n : {5, 8, 17, 40, 64, 100, 131})
        every_position(cpu, n);
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16})
        for (int d : {5, 16, 40, 64, 100})
            for (int n_q : {1, 3, 64, 70})
                for (int n_kv : {1, 9, 16, 37, 64, 77, 130})
                    for (bool masked : {false, true})
                        attention(cpu, type, d, n_q, n_kv, masked);
    ggml_backend_free(cpu);
    std::printf("%d cases, %d failed\n", cases, failures);
    return failures != 0;
}
