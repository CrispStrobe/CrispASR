// test-cpu-demucs.cpp: core/cpu_demucs.h against the layers of Demucs (hdemucs.py) written as plain loops in double
// precision. Tensors here are [channel][band][time], the time branch has one band.
#include "core/cpu_demucs.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <functional>
#include <random>

using namespace core_cpu_demucs;
using Values = std::vector<float>;

static std::mt19937 rng(1);

static Values noise(size_t n, float scale) {
    std::normal_distribution<float> normal(0.0f, scale);
    Values v(n);
    for (float& x : v)
        x = normal(rng);
    return v;
}

struct Signal {
    int C, F, T;
    std::vector<double> v;
    Signal(int c, int f, int t) : C(c), F(f), T(t), v((size_t)c * f * t) {}
    double& at(int c, int f, int t) { return v[((size_t)c * F + f) * T + t]; }
    double get(int c, int f, int t) const {
        return f < 0 || f >= F || t < 0 || t >= T ? 0.0 : v[((size_t)c * F + f) * T + t];
    }
};

static double gelu(double x) {
    return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
}

// w [out][in][Kf][Kt]
static Signal conv(const Signal& x, const Values& w, const Values& b, int out, int Kf, int Kt, int stride_f,
                   int stride_t, int pad_f, int pad_t, int dilation, int out_F, int out_T) {
    Signal y(out, out_F, out_T);
    for (int o = 0; o < out; o++)
        for (int f = 0; f < out_F; f++)
            for (int t = 0; t < out_T; t++) {
                double sum = b[o];
                for (int i = 0; i < x.C; i++)
                    for (int kf = 0; kf < Kf; kf++)
                        for (int kt = 0; kt < Kt; kt++)
                            sum += (double)w[(((size_t)o * x.C + i) * Kf + kf) * Kt + kt] *
                                   x.get(i, f * stride_f - pad_f + kf, t * stride_t - pad_t + kt * dilation);
                y.at(o, f, t) = sum;
            }
    return y;
}

static void norm(Signal& x, const Values& w, const Values& b) { // of every band
    for (int f = 0; f < x.F; f++) {
        double mean = 0, var = 0;
        for (int c = 0; c < x.C; c++)
            for (int t = 0; t < x.T; t++)
                mean += x.at(c, f, t) / (x.C * x.T);
        for (int c = 0; c < x.C; c++)
            for (int t = 0; t < x.T; t++)
                var += std::pow(x.at(c, f, t) - mean, 2) / (x.C * x.T);
        for (int c = 0; c < x.C; c++)
            for (int t = 0; t < x.T; t++)
                x.at(c, f, t) = (x.at(c, f, t) - mean) / std::sqrt(var + 1e-5) * w[c] + b[c];
    }
}

static Signal glu(const Signal& x) {
    Signal y(x.C / 2, x.F, x.T);
    for (int c = 0; c < y.C; c++)
        for (int f = 0; f < x.F; f++)
            for (int t = 0; t < x.T; t++)
                y.at(c, f, t) = x.get(c, f, t) / (1.0 + std::exp(-x.get(y.C + c, f, t)));
    return y;
}

struct Residuals { // the packed layers and the same as loops
    std::vector<ResidualLayer> packed;
    std::vector<Values> w1, b1, w2, b2;
    std::vector<int> hidden;
    bool ok = true;

    Residuals(int C, const std::vector<int>& sizes, bool with_norm) : hidden(sizes) {
        for (size_t d = 0; d < sizes.size(); d++) {
            const int H = sizes[d], dilation = 1 << d;
            w1.push_back(noise((size_t)H * C * 3, 0.1f)), b1.push_back(noise(H, 0.1f));
            w2.push_back(noise((size_t)2 * C * H, 0.3f)), b2.push_back(noise(2 * C, 0.1f));
            ResidualLayer layer;
            layer.hidden = H, layer.norm1 = layer.norm2 = with_norm;
            if (with_norm) {
                layer.norm1_w = noise(H, 1.0f), layer.norm1_b = noise(H, 1.0f);
                layer.norm2_w = noise(2 * C, 1.0f), layer.norm2_b = noise(2 * C, 1.0f);
            }
            layer.scale = noise(C, 0.5f);
            ok &= pack_padded(layer.dilated, w1[d], b1[d], 3, C, H, dilation, dilation) &&
                  pack_padded(layer.up, w2[d], b2[d], 1, H, 2 * C, 1, 0);
            packed.push_back(layer);
        }
    }
    void loops(Signal& x) const {
        for (size_t d = 0; d < packed.size(); d++) {
            const ResidualLayer& layer = packed[d];
            Signal h = conv(x, w1[d], b1[d], hidden[d], 1, 3, 1, 1, 0, 1 << d, 1 << d, x.F, x.T);
            if (layer.norm1)
                norm(h, layer.norm1_w, layer.norm1_b);
            for (double& v : h.v)
                v = gelu(v);
            Signal wide = conv(h, w2[d], b2[d], 2 * x.C, 1, 1, 1, 1, 0, 0, 1, x.F, x.T);
            if (layer.norm2)
                norm(wide, layer.norm2_w, layer.norm2_b);
            const Signal y = glu(wide);
            for (int c = 0; c < x.C; c++)
                for (int f = 0; f < x.F; f++)
                    for (int t = 0; t < x.T; t++)
                        x.at(c, f, t) += layer.scale[c] * y.get(c, f, t);
        }
    }
};

// The operation `build` adds to a graph, on x [F][T][C]
static Values run_graph(const Signal& x, int threads,
                        const std::function<ggml_tensor*(ggml_context*, ggml_tensor*)>& build) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, threads);
    ggml_context* g = ggml_init({(size_t)1 << 20, nullptr, true});
    ggml_tensor* in = ggml_new_tensor_3d(g, GGML_TYPE_F32, x.C, x.T, x.F);
    ggml_tensor* out = build(g, in);
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(g, backend);
    for (int f = 0, i = 0; f < x.F; f++)
        for (int t = 0; t < x.T; t++)
            for (int c = 0; c < x.C; c++)
                ((float*)in->data)[i++] = (float)x.get(c, f, t);
    ggml_backend_graph_compute(backend, gf);
    Values y((const float*)out->data, (const float*)out->data + ggml_nelements(out));
    ggml_backend_buffer_free(buffer);
    ggml_free(g);
    ggml_backend_free(backend);
    return y;
}

static double difference(const Values& y, const Signal& expected) { // y [F][T][C]
    if (y.size() != expected.v.size())
        return 1e9;
    double worst = 0;
    size_t i = 0;
    for (int f = 0; f < expected.F; f++)
        for (int t = 0; t < expected.T; t++)
            for (int c = 0; c < expected.C; c++)
                worst = std::max(worst, std::fabs(y[i++] - expected.get(c, f, t)));
    return worst;
}

static Signal random_signal(int C, int F, int T) {
    Signal x(C, F, T);
    const Values v = noise(x.v.size(), 1.0f);
    std::copy(v.begin(), v.end(), x.v.begin());
    return x;
}

static Values frames(const Signal& x) { // [T][C] of the time branch
    Values v;
    for (int t = 0; t < x.T; t++)
        for (int c = 0; c < x.C; c++)
            v.push_back((float)x.get(c, 0, t));
    return v;
}

int main() {
    double worst = 0;
    bool ok = true;
    const auto check = [&](const char* what, double d) {
        printf("%-10s max difference %.2e\n", what, d);
        worst = std::max(worst, d);
    };
    // channels in, channels out, bands, frames, threads, norms
    const int cases[][6] = {{4, 16, 32, 21, 4, 1}, {16, 32, 8, 300, 3, 1}, {5, 16, 16, 1, 1, 0}, {48, 96, 12, 9, 2, 1}};
    for (const auto& k : cases) {
        const int in = k[0], out = k[1], F = k[2], T = k[3], threads = k[4];
        {
            const Values w = noise((size_t)out * in * 8, 0.2f), b = noise(out, 0.1f),
                         rw = noise((size_t)2 * out * out, 0.2f), rb = noise(2 * out, 0.1f);
            const Residuals inner(out, {out / 8, 5}, k[5]);
            Encoder e;
            ok &= inner.ok && e.pack(w, b, 8, in, out, 4, 2) && pack_padded(e.rewrite, rw, rb, 1, out, 2 * out, 1, 0);
            e.layers = inner.packed;
            const auto expected = [&](Signal y) {
                for (double& v : y.v)
                    v = gelu(v);
                inner.loops(y);
                return glu(conv(y, rw, rb, 2 * out, 1, 1, 1, 1, 0, 0, 1, y.F, y.T));
            };
            const Signal x = random_signal(in, F, T);
            check("encode",
                  difference(run_graph(x, threads, [&](ggml_context* g, ggml_tensor* t) { return encode(g, t, e); }),
                             expected(conv(x, w, b, out, 8, 1, 4, 1, 2, 0, 1, F / 4, T))));
            const int n = 4 * T + 3, to = (n + 3) / 4; // a length that is no multiple of the stride
            const Signal s = random_signal(in, 1, n);
            Values y((size_t)to * out);
            Work work;
            e.run_time(frames(s).data(), n, to, y.data(), work, threads);
            check("run_time", difference(y, expected(conv(s, w, b, out, 1, 8, 1, 4, 0, 2, 1, 1, to))));
        }
        for (const bool last : {false, true}) { // from `out` channels to `in`
            const Values w = noise((size_t)out * in * 8, 0.2f), b = noise(in, 0.1f),
                         rw = noise((size_t)2 * out * out * 9, 0.05f), rb = noise(2 * out, 0.1f),
                         rw1(rw.begin(), rw.begin() + (size_t)2 * out * out * 3);
            const Residuals inner(out, {out / 8, 5}, k[5]);
            Decoder d;
            ok &= inner.ok && d.pack(w, b, 8, out, in, 4, 2, !last) &&
                  d.rewrite_2d.pack(rw.data(), rb.data(), 3, 3, out, 2 * out, 1, 1) &&
                  pack_padded(d.rewrite_1d, rw1, rb, 3, out, 2 * out, 1, 1);
            d.layers = inner.packed;
            const auto transposed = [&](Signal y, bool freq, int size) {
                y = glu(y);
                inner.loops(y);
                Signal z(in, freq ? size : 1, freq ? y.T : size);
                for (int o = 0; o < in; o++)
                    for (int p = 0; p < size; p++)
                        for (int q = 0; q < (freq ? y.T : 1); q++) {
                            double sum = b[o];
                            for (int from = 0; from < (freq ? y.F : y.T); from++) {
                                const int tap = p + 2 - 4 * from;
                                if (tap >= 0 && tap < 8)
                                    for (int i = 0; i < out; i++)
                                        sum += (double)w[((size_t)i * in + o) * 8 + tap] *
                                               (freq ? y.at(i, from, q) : y.at(i, 0, from));
                            }
                            (freq ? z.at(o, p, q) : z.at(o, 0, p)) = last ? sum : gelu(sum);
                        }
                return z;
            };
            const Signal x = random_signal(out, F / 4, T);
            check("decode",
                  difference(run_graph(x, threads, [&](ggml_context* g, ggml_tensor* t) { return decode(g, t, d); }),
                             transposed(conv(x, rw, rb, 2 * out, 3, 3, 1, 1, 1, 1, 1, F / 4, T), true, F)));
            const Signal s = random_signal(out, 1, T);
            for (const int n : {4 * T, 4 * T - 3}) {
                Values y((size_t)n * in), copy = frames(s);
                Work work;
                d.run_time(copy.data(), T, y.data(), n, work, threads);
                check("run_time",
                      difference(y, transposed(conv(s, rw1, rb, 2 * out, 1, 3, 1, 1, 0, 1, 1, 1, T), false, n)));
            }
        }
    }
    ok &= worst < 2e-4;
    printf("%s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
