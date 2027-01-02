// CPU implementation of the local-feature sanoTTS MMS front and universal-mms-s128.
// Inputs and outputs are contiguous [time, channels]. Each projection builds a short
// graph so long utterances need only one set of convolution windows at a time.
#pragma once

#include "core/fft.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace sano_mms {
using Vec = std::vector<float>;

class Network {
    ggml_context* weights;
    ggml_backend_t cpu;

    ggml_tensor* tensor(const std::string& name, int cols, int rows = 1, bool linear = false) const {
        auto* t = ggml_get_tensor(weights, name.c_str());
        if (!t || t->ne[0] != cols || t->ne[1] != rows || ggml_nelements(t) != cols * rows ||
            (t->type != GGML_TYPE_F32 && (!linear || (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_Q8_0))))
            throw std::runtime_error("invalid sano MMS tensor " + name);
        return t;
    }

    const float* values(const std::string& name, int cols, int rows = 1) const {
        return static_cast<const float*>(tensor(name, cols, rows)->data);
    }

    // Temporal convolution via im2col, or a pointwise projection when kernel == 1.
    Vec project(const Vec& x, int in, int out, const std::string& w, const std::string& b, int kernel = 1,
                bool replicate = false, bool silu = false, bool gelu = false) const {
        int n = int(x.size()) / in;
        auto* weight = tensor(w, in * kernel, out, true);
        auto* bias = tensor(b, out);
        size_t bytes = 65536 + sizeof(float) * n * (in * kernel + out * 3);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({bytes, nullptr, false}), ggml_free);
        auto* c = ctx.get();
        if (!c)
            throw std::bad_alloc();
        auto* input = ggml_new_tensor_2d(c, GGML_TYPE_F32, in * kernel, n);
        auto* dst = static_cast<float*>(input->data);
        if (kernel == 1) {
            memcpy(dst, x.data(), x.size() * sizeof(float));
        } else {
            for (int t = 0; t < n; ++t)
                for (int j = 0; j < in; ++j)
                    for (int k = 0; k < kernel; ++k) {
                        int f = t + k - kernel / 2;
                        if (replicate)
                            f = std::clamp(f, 0, n - 1);
                        *dst++ = f < 0 || f >= n ? 0 : x[f * in + j];
                    }
        }
        auto* y = ggml_add(c, ggml_mul_mat(c, weight, input), bias);
        if (silu)
            y = ggml_silu(c, y);
        if (gelu)
            y = ggml_gelu_erf(c, y);
        auto* graph = ggml_new_graph_custom(c, 32, false);
        ggml_build_forward_expand(graph, y);
        if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("sano MMS projection failed");
        auto* p = static_cast<float*>(y->data);
        return Vec(p, p + n * out);
    }

    Vec stack(Vec x, const std::string& prefix, int width, int kernel) const {
        for (int i = 0; i < 3; ++i) {
            auto k = prefix + std::to_string(i);
            auto h = project(x, width, width, k + "_C0.weight", k + "_C0.bias", kernel, false, true);
            auto y = project(h, width, width, k + "_C1.weight", k + "_C1.bias", kernel);
            float scale = values(k + ".scale", 1)[0];
            for (size_t j = 0; j < x.size(); ++j)
                x[j] += scale * y[j];
        }
        return x;
    }

    void normalize(Vec& x, const std::string& name) const {
        auto* scale = values(name + "_w", 128);
        auto* offset = values(name + "_b", 128);
        for (size_t i = 0; i < x.size(); i += 128) {
            double sum = 0, sq = 0;
            for (int j = 0; j < 128; ++j) {
                double v = x[i + j];
                sum += v;
                sq += v * v;
            }
            double mean = sum / 128, inv = 1 / std::sqrt(sq / 128 - mean * mean + 1e-5);
            for (int j = 0; j < 128; ++j)
                x[i + j] = float((x[i + j] - mean) * inv * scale[j] + offset[j]);
        }
    }

    Vec controls(Vec mel) const {
        const int n = int(mel.size()) / 100;
        for (auto& m : mel)
            m = (m + 4) * .25f;
        Vec x = project(mel, 100, 128, "inp_w", "inp_b", 3, true);
        for (int i = 0; i < 5; ++i) {
            auto prefix = "b" + std::to_string(i) + "_";
            auto* dw = values(prefix + "dw_w", 5, 128);
            auto* bias = values(prefix + "dw_b", 128);
            auto* gamma = values(prefix + "gamma", 128);
            Vec h(x.size());
            for (int t = 0; t < n; ++t)
                for (int c = 0; c < 128; ++c) {
                    float v = bias[c];
                    for (int j = 0; j < 5; ++j)
                        v += x[128 * std::clamp(t + j - 3, 0, n - 1) + c] * dw[5 * c + j];
                    h[t * 128 + c] = v;
                }
            normalize(h, prefix + "n");
            h = project(h, 128, 256, prefix + "p1_w", prefix + "p1_b", 1, false, false, true);
            h = project(h, 256, 128, prefix + "p2_w", prefix + "p2_b");
            for (size_t j = 0; j < x.size(); ++j)
                x[j] += gamma[j % 128] * h[j];
        }
        normalize(x, "norm");
        return project(x, 128, 66, "head_w", "head_b");
    }

    // SplitMix64 counter noise is indexed by frame and frequency, independent of chunking.
    static double uniform(uint64_t key) {
        uint64_t z = key + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
    }

    static double interp(const float* x, int n, double pos) {
        pos = std::clamp(pos, 0., double(n - 1));
        int i = std::min(int(pos), n - 2);
        return x[i] + (pos - i) * (x[i + 1] - x[i]);
    }

    // Inverse real transform via a forward transform of the conjugate spectrum.
    static void inverse(Vec& re, Vec& im) {
        int n = int(re.size());
        for (int i = 1; i < n / 2; ++i) {
            re[n - i] = re[i];
            im[n - i] = im[i];
            im[i] = -im[i];
        }
        im[0] = im[n / 2] = 0;
        core_fft::fft_radix2_inplace(re.data(), im.data(), n);
        for (auto& v : re)
            v /= n;
    }

    Vec render(const Vec& h, uint32_t seed) const {
        constexpr double tau = 6.283185307179586;
        constexpr int hop = 256;
        const int frames = int(h.size()) / 66;
        auto* theta = values("theta", 80);
        auto* matrix = values("phase", 40, 513);
        const double mel = 1 / std::log1p(12000. / 700);
        Vec audio((frames - 1) * hop), prev(1025), re(1025), im(1024), noise(512), imag(512), phase(513);
        double angle = 0, last = 0;
        for (int t = 0; t < frames; ++t) {
            const float* p = h.data() + 66 * t;
            double f0 = 200 * std::exp(0.5 * p[0]), voicing = 1 / (1 + std::exp(-double(p[1])));
            if (!std::isfinite(f0) || f0 > 24000)
                throw std::runtime_error("invalid fundamental frequency");
            for (int bin = 0; bin <= 512; ++bin) {
                float v = 0;
                for (int j = 0; j < 40; ++j)
                    v += matrix[40 * bin + j] * p[2 + j];
                phase[bin] = v;
            }
            re.assign(1024, 0);
            im.assign(1024, 0);
            for (int k = 1; k <= 80; ++k) {
                double freq = k * f0;
                double db = interp(p + 2, 40, 39 * mel * std::log1p(freq / 700));
                double amp = 512 * std::exp(std::min(db, 4.)) * voicing * std::clamp((11400 - freq) / 600, 0., 1.);
                double phi = theta[k - 1] + interp(phase.data(), 513, freq * 1024 / 24000);
                re[k] = float(amp * std::sin(phi));
                im[k] = float(-amp * std::cos(phi));
            }
            inverse(re, im);
            re.push_back(re[0]);
            for (int k = 0; k <= 256; ++k) {
                uint64_t key = (seed * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(t) << 20) ^ uint64_t(k);
                double db = interp(p + 42, 24, 23 * mel * std::log1p(k * 24000. / (512 * 700)));
                double mag = std::exp(std::min(db, 4.)) * std::sqrt(-2 * std::log1p(-uniform(key)));
                double arg = tau * uniform(key ^ 0xd1b54a32d192ed03ULL);
                noise[k] = float(mag * std::cos(arg));
                imag[k] = float(mag * std::sin(arg));
            }
            inverse(noise, imag);
            for (int j = 0; j < hop; ++j) {
                double a = double(j) / hop;
                double win = .5 - .5 * std::cos(tau * j / 512);
                double norm = win * win + (1 - win) * (1 - win);
                if (t + 1 < frames)
                    audio[t * hop + j] += float(noise[hop + j] * (1 - win) / norm);
                if (t) {
                    angle = std::fmod(angle + tau * (last + a * (f0 - last)) / 24000, tau);
                    double pos = angle * 1024 / tau;
                    audio[(t - 1) * hop + j] += float((1 - a) * interp(prev.data(), 1025, pos) +
                                                      a * interp(re.data(), 1025, pos) + noise[j] * win / norm);
                }
            }
            prev.swap(re);
            last = f0;
        }
        return audio;
    }

public:
    Network(ggml_context* weights_, ggml_backend_t cpu_) : weights(weights_), cpu(cpu_) {}

    template <class Dump> Vec synth(const std::vector<int64_t>& ids, float speed, uint32_t seed, Dump dump) const {
        if (ids.size() < 3 || ids.size() > 256 || !std::isfinite(speed) || speed <= 0)
            return {};
        auto* de = values("DUR_EMB", 26, 123);
        auto* ae = values("AC_EMB", 48, 123);
        Vec duration(ids.size() * 29), tokens(ids.size() * 50);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= 123)
                return {};
            std::copy_n(de + ids[i] * 26, 26, duration.data() + i * 29);
            duration[i * 29 + 28] = 1;
            std::copy_n(ae + ids[i] * 48, 48, tokens.data() + i * 50);
        }
        duration = project(duration, 29, 26, "DUR_PROJ.weight", "DUR_PROJ.bias");
        duration = stack(std::move(duration), "DUR_B", 26, 3);
        duration = project(duration, 26, 1, "DUR_OUT.weight", "DUR_OUT.bias");
        int count = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            float& d = duration[i];
            if (!std::isfinite(d))
                return {};
            d = std::clamp(std::nearbyint(std::max(std::exp(d), 1.f) * speed), 1.f, 80.f);
            count += int(d);
            tokens[i * 50 + 49] = std::log1p(d) / std::log1p(80.f);
        }
        dump("durations", duration);
        tokens = project(tokens, 50, 48, "AC_TPROJ.weight", "AC_TPROJ.bias");
        tokens = stack(std::move(tokens), "AC_TB", 48, 5);
        dump("token_x", tokens);
        Vec x(count * 51);
        int frame = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            int n = int(duration[i]);
            for (int j = 0; j < n; ++j, ++frame) {
                std::copy_n(tokens.data() + i * 48, 48, x.data() + frame * 51);
                x[frame * 51 + 50] = float(j) / std::max(1, n - 1);
            }
        }
        x = project(x, 51, 48, "AC_FPROJ.weight", "AC_FPROJ.bias");
        x = stack(std::move(x), "AC_FB", 48, 5);
        x = project(x, 48, 100, "AC_OUT.weight", "AC_OUT.bias");
        dump("mel", x);
        x = controls(std::move(x));
        dump("controls", x);
        return render(x, seed);
    }
};
} // namespace sano_mms
