#pragma once
#include "tensor.h"
#include <array>
#include <complex>

namespace voice {
using Row = std::vector<double>;
constexpr double pi = 3.14159265358979323846264338327950288;

struct Dense {
    size_t input, output;
    const Values &weights, &bias;

    Dense(const Model &m, const string &name, size_t in, size_t out)
        : input(in), output(out), weights(m(name + "_w", {out, in})), bias(m(name + "_b", {out})) {}

    Row operator()(const Row &x) const {
        Row y(output);
        for (size_t j = 0; j < output; ++j) {
            double dot = bias[j];
            for (size_t i = 0; i < input; ++i) dot += weights[j * input + i] * x[i];
            y[j] = dot;
        }
        return y;
    }
};

struct ChannelNorm {
    const Values &scale, &offset;
    ChannelNorm(const Model &m, const string &name)
        : scale(m(name + "_w", {128})), offset(m(name + "_b", {128})) {}

    void operator()(Row &x) const {
        double mean = 0, variance = 0;
        for (auto v : x) mean += v;
        mean /= 128;
        for (auto v : x) variance += (v - mean) * (v - mean);
        double inv = 1.0 / std::sqrt(variance / 128 + 1e-5);
        for (size_t i = 0; i < 128; ++i)
            x[i] = (x[i] - mean) * inv * scale[i] + offset[i];
    }
};

inline size_t edge(size_t t, size_t k, size_t left, size_t frames) {
    auto pos = t + k;
    return pos < left ? 0 : std::min(frames - 1, pos - left);
}

using Controls = std::vector<Row>;
inline Controls predict_controls(const Model &m, const Sequence &mel) {
    const auto &w = m("inp_w", {128, 100, 3});
    const auto &b = m("inp_b", {128});
    std::vector<Row> x(mel.frames, Row(128));
    for (size_t t = 0; t < mel.frames; ++t) {
        std::array<double, 300> patch;
        for (size_t i = 0; i < 100; ++i)
            for (size_t k = 0; k < 3; ++k)
                patch[3 * i + k] = (mel[edge(t, k, 1, mel.frames)][i] + 4.0) / 4.0;
        for (size_t c = 0; c < 128; ++c) {
            double dot = b[c];
            for (size_t j = 0; j < patch.size(); ++j)
                dot += w[c * patch.size() + j] * patch[j];
            x[t][c] = dot;
        }
    }

    for (int block = 0; block < 5; ++block) {
        string p = "b" + std::to_string(block) + "_";
        const auto &dw = m(p + "dw_w", {128, 1, 5});
        const auto &bias = m(p + "dw_b", {128});
        const auto &gamma = m(p + "gamma", {128});
        ChannelNorm normalize(m, p + "n");
        Dense expand(m, p + "p1", 128, 256), reduce(m, p + "p2", 256, 128);
        auto next = x;
        for (size_t t = 0; t < mel.frames; ++t) {
            Row z(128);
            for (size_t c = 0; c < 128; ++c) {
                double sum = bias[c];
                for (size_t k = 0; k < 5; ++k)
                    sum += dw[c * 5 + k] * x[edge(t, k, 3, mel.frames)][c];
                z[c] = sum;
            }
            normalize(z);
            Row h = expand(z);
            for (double &v : h) v *= 0.5 * std::erfc(-v / std::sqrt(2.0));
            Row residual = reduce(h);
            for (size_t c = 0; c < 128; ++c) next[t][c] += gamma[c] * residual[c];
        }
        x.swap(next);
    }
    ChannelNorm normalize(m, "norm");
    Dense head(m, "head", 128, 66);
    for (auto &row : x) {
        normalize(row);
        row = head(row);
        for (double value : row) require(std::isfinite(value), "Non-finite control");
    }
    return x;
}

using Complex = std::complex<double>;

// Radix-2 Fourier transform, with normalization on the inverse pass.
template<size_t N>
void transform(std::array<Complex, N> &a, bool inverse) {
    static_assert(N >= 2 && !(N & (N - 1)));
    size_t j = 0;
    for (size_t i = 1; i < N; ++i) {
        size_t bit = N / 2;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if (j > i) std::swap(a[i], a[j]);
    }
    for (size_t span = 2; span <= N; span *= 2) {
        Complex step = std::polar(1.0, (inverse ? 2 : -2) * pi / span);
        for (size_t base = 0; base < N; base += span) {
            Complex phase(1, 0);
            for (size_t k = 0; k < span / 2; ++k) {
                Complex &lo = a[base + k], &hi = a[base + k + span / 2];
                Complex rotated = hi * phase;
                hi = lo - rotated;
                lo += rotated;
                phase *= step;
            }
        }
    }
    if (inverse) for (Complex &v : a) v /= double(N);
}

inline double log_band(const double *bands, size_t count, double frequency) {
    static const double span = std::log1p(12000.0 / 700);
    double x = std::log1p(std::min(12000.0, frequency) / 700) * (count - 1) / span;
    size_t i = std::min(size_t(x), count - 2);
    return bands[i] + (x - i) * (bands[i + 1] - bands[i]);
}

struct Harmonics {
    double f0;
    // Complex coefficients encode amplitude and phase offset together.
    std::array<Complex, 80> coeff{};
    size_t active = 0;

    Harmonics(const Row &h, const Values &theta) {
        f0 = 200 * std::exp(h[0] / 2);
        require(std::isfinite(f0), "Non-finite fundamental frequency");
        double voicing = 1 / (1 + std::exp(-h[1]));
        const double *bands = h.data() + 2;
        std::array<Complex, 1024> spectrum;
        for (size_t k = 0; k <= 512; ++k)
            spectrum[k] = log_band(bands, 40, 24000.0 * k / 1024);
        for (size_t k = 513; k < 1024; ++k) spectrum[k] = spectrum[1024 - k];
        transform(spectrum, true);
        // Keep the causal part of the real cepstrum to recover minimum phase.
        for (size_t k = 0; k < 1024; ++k) {
            double gain = k == 0 || k == 512 ? 1 : k < 512 ? 2 : 0;
            spectrum[k] = spectrum[k].real() * gain;
        }
        transform(spectrum, false);

        for (size_t k = 0; k < coeff.size(); ++k) {
            double f = (k + 1) * f0;
            if (f >= 11400) break;
            double amplitude = std::exp(std::min(log_band(bands, 40, f), 4.0));
            amplitude *= voicing * std::min(1.0, (11400 - f) / 600);
            double bin = f * 1024 / 24000;
            size_t i = size_t(bin);
            double offset = spectrum[i].imag() * (1 - (bin - i)) + spectrum[i + 1].imag() * (bin - i);
            coeff[k] = std::polar(amplitude, theta[k] + offset);
            ++active;
        }
    }
};

inline double uniform53(uint64_t key) {
    uint64_t bits = key + 0x9E3779B97F4A7C15ULL;
    bits = (bits ^ (bits >> 30)) * 0xBF58476D1CE4E5B9ULL;
    bits = (bits ^ (bits >> 27)) * 0x94D049BB133111EBULL;
    bits ^= bits >> 31;
    return double(bits >> 11) * 0x1p-53;
}

inline Complex gaussian(size_t frame, size_t bin) {
    uint64_t key = (7ULL * 0x9E3779B97F4A7C15ULL) ^ (uint64_t(frame) << 20) ^ bin;
    double radius = std::sqrt(-2 * std::log(1 - uniform53(key)));
    return std::polar(radius, 2 * pi * uniform53(key ^ 0xD1B54A32D192ED03ULL));
}

inline Row noise(const Controls &controls) {
    std::array<double, 512> window;
    for (size_t i = 0; i < 512; ++i) window[i] = 0.5 - 0.5 * std::cos(2 * pi * i / 512);
    Row y((controls.size() - 1) * 256), norm(y.size());
    for (size_t t = 0; t < controls.size(); ++t) {
        std::array<Complex, 512> spectrum;
        for (size_t k = 0; k <= 256; ++k) {
            double level = log_band(controls[t].data() + 42, 24, 24000.0 * k / 512);
            spectrum[k] = gaussian(t, k) * std::exp(std::min(level, 4.0));
        }
        spectrum[0] = spectrum[0].real();
        spectrum[256] = spectrum[256].real();
        for (size_t k = 257; k < 512; ++k) spectrum[k] = std::conj(spectrum[512 - k]);
        transform(spectrum, true);
        for (size_t k = 0; k < 512; ++k) {
            size_t index = 256 * t + k;
            if (index < 256 || index - 256 >= y.size()) continue;
            y[index - 256] += window[k] * spectrum[k].real();
            norm[index - 256] += window[k] * window[k];
        }
    }
    for (size_t i = 0; i < y.size(); ++i) y[i] /= norm[i];
    return y;
}

inline Values render(const Model &m, const Controls &controls) {
    const auto &theta = m("theta", {80});
    auto hiss = noise(controls);
    Values samples(hiss.size());
    double phase = 0;
    Harmonics left(controls.front(), theta);
    for (size_t t = 1; t < controls.size(); ++t) {
        Harmonics right(controls[t], theta);
        for (size_t j = 0; j < 256; ++j) {
            double alpha = j / 256.0;
            double f0 = (1 - alpha) * left.f0 + alpha * right.f0;
            phase = std::fmod(phase + (2 * pi / 24000) * f0, 2 * pi);
            Complex fundamental = std::polar(1.0, phase), osc = fundamental;
            double wave = 0;
            for (size_t k = 0; k < std::max(left.active, right.active); ++k) {
                // Both waves share the oscillator, so the crossfade distributes over it.
                Complex blend = (1 - alpha) * left.coeff[k] + alpha * right.coeff[k];
                wave += (osc * blend).imag();
                osc *= fundamental;
            }
            size_t index = (t - 1) * 256 + j;
            samples[index] = static_cast<float>(wave + hiss[index]);
        }
        left = right;
    }
    return samples;
}
} // namespace voice
