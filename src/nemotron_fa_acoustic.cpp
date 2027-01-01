#include "nemotron_fa_acoustic.h"
#include "nemotron_fa_frontend.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace nemotron_fa {
namespace {

bool finite(const std::vector<float>& x) {
    return std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); });
}

size_t elements(int rows, int cols) {
    return size_t(rows) * cols;
}

float dot(const float* a, const float* b, int n) {
    // Separate accumulators permit vectorization without changing the order
    // of time/head operations. Accumulate in FP32, not checkpoint BF16.
    float s[4] = {};
    int i = 0;
    for (; i + 3 < n; i += 4)
        for (int j = 0; j < 4; ++j)
            s[j] += a[i + j] * b[i + j];
    float sum = (s[0] + s[1]) + (s[2] + s[3]);
    for (; i < n; ++i)
        sum += a[i] * b[i];
    return sum;
}

const float* require(const acoustic_weights& w, const std::string& name, std::initializer_list<int> shape) {
    const auto* p = w.get(name, shape);
    if (!p)
        throw std::runtime_error("missing or malformed weight: " + name);
    return p;
}

void emit(const acoustic_observer& observe, const std::string& name, int window, int rows, int width,
          const std::vector<float>& x) {
    if (!finite(x))
        throw std::runtime_error("nonfinite acoustic activation: " + name);
    if (observe)
        observe(name, window, rows, width, x);
}

void norm_row(float* x, int width, const float* w, const float* b) {
    double sum = 0.0;
    for (int i = 0; i < width; ++i)
        sum += x[i];
    const float mean = float(sum / width);
    double var = 0.0;
    for (int i = 0; i < width; ++i) {
        const double d = double(x[i]) - mean;
        var += d * d;
    }
    const float inv = 1.0f / std::sqrt(float(var / width) + 1e-5f);
    for (int i = 0; i < width; ++i)
        x[i] = (x[i] - mean) * inv * w[i] + b[i];
}

void normalize(const acoustic_weights& weights, const std::string& name, std::vector<float>& x, int rows, int width,
               int threads) {
    const auto* w = require(weights, name + ".weight", {width});
    const auto* b = require(weights, name + ".bias", {width});
    core_parallel::for_each_chunk(rows, threads, [&](int begin, int end) {
        for (int t = begin; t < end; ++t)
            norm_row(x.data() + elements(t, width), width, w, b);
    });
}

void project(const acoustic_weights& w, const std::string& name, const std::vector<float>& x, int rows, int in, int out,
             bool bias, bool pointwise, std::vector<float>& result) {
    if (!w.linear(name, x, rows, in, out, bias, pointwise, result) || result.size() != elements(rows, out) ||
        !finite(result))
        throw std::runtime_error("invalid acoustic projection: " + name);
}

void residual(std::vector<float>& x, const std::vector<float>& y) {
    for (size_t i = 0; i < x.size(); ++i)
        x[i] += y[i];
}

void rope(float* x, int half, const float* c, const float* s) {
    for (int i = 0; i < half; ++i) {
        const float a = x[i], b = x[i + half];
        x[i] = a * c[i] - b * s[i];
        x[i + half] = b * c[i] + a * s[i];
    }
}

bool softmax_row(float* x, int n, bool log) {
    const float largest = *std::max_element(x, x + n);
    double sum = 0;
    for (int i = 0; i < n; ++i)
        sum += std::exp(x[i] - largest);
    if (!(sum > 0) || !std::isfinite(sum))
        return false;
    const float l = float(std::log(sum));
    for (int i = 0; i < n; ++i)
        x[i] = log ? (x[i] - largest) - l : float(std::exp(x[i] - largest) / sum);
    return true;
}

void attention(const acoustic_weights& w, const std::string& p, const std::vector<float>& x, int rows, int width,
               int heads, std::vector<float>& result, int threads) {
    const int d = width / heads, half = d / 4; // half of the head rotates, split into two halves
    std::vector<float> qkv;
    project(w, p + ".w_qkv", x, rows, width, 3 * width, false, false, qkv);
    const auto* qw = require(w, p + ".q_norm.weight", {d});
    const auto* qb = require(w, p + ".q_norm.bias", {d});
    const auto* kw = require(w, p + ".k_norm.weight", {d});
    const auto* kb = require(w, p + ".k_norm.bias", {d});
    std::vector<float> cs(elements(rows, half)), sn(cs.size());
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < half; ++i) {
            const float a = float(t) / std::pow(10000.0f, float(i) / half);
            cs[elements(t, half) + i] = std::cos(a);
            sn[elements(t, half) + i] = std::sin(a);
        }
    core_parallel::for_each_chunk(rows, threads, [&](int begin, int end) {
        for (int t = begin; t < end; ++t)
            for (int h = 0; h < heads; ++h) {
                auto* q = qkv.data() + elements(t, 3 * width) + h * d;
                auto* k = q + width;
                norm_row(q, d, qw, qb);
                norm_row(k, d, kw, kb);
                rope(q, half, cs.data() + elements(t, half), sn.data() + elements(t, half));
                rope(k, half, cs.data() + elements(t, half), sn.data() + elements(t, half));
            }
    });
    if (!finite(qkv))
        throw std::runtime_error("nonfinite Q/K normalization");
    std::vector<float> joined(elements(rows, width), 0.0f);
    const float scale = 1.0f / std::sqrt(float(d));
    // Full unmasked attention: every row is valid (each chunk is sliced to
    // valid mel frames before stacking). Each task owns one query/head.
    core_parallel::for_each_chunk(rows * heads, threads, [&](int begin, int end) {
        std::vector<float> scores(rows);
        for (int task = begin; task < end; ++task) {
            const int t = task / heads, h = task % heads;
            const auto* q = qkv.data() + elements(t, 3 * width) + h * d;
            for (int j = 0; j < rows; ++j)
                scores[j] = dot(q, qkv.data() + elements(j, 3 * width) + width + h * d, d) * scale;
            if (!softmax_row(scores.data(), rows, false)) {
                std::fill_n(joined.data() + elements(t, width) + h * d, d, NAN);
                continue;
            }
            auto* out = joined.data() + elements(t, width) + h * d;
            for (int j = 0; j < rows; ++j) {
                const auto* v = qkv.data() + elements(j, 3 * width) + 2 * width + h * d;
                for (int i = 0; i < d; ++i)
                    out[i] += scores[j] * v[i];
            }
        }
    });
    if (!finite(joined))
        throw std::runtime_error("nonfinite attention output");
    project(w, p + ".out_proj", joined, rows, width, width, true, false, result);
}

} // namespace

bool acoustic_weights::linear(const std::string& name, const std::vector<float>& input, int rows, int in, int out,
                              bool bias, bool pointwise, std::vector<float>& output) const {
    output.clear();
    if (rows <= 0 || in <= 0 || out <= 0 || input.size() != elements(rows, in))
        return false;
    const auto* w = pointwise ? get(name + ".weight", {out, in, 1}) : get(name + ".weight", {out, in});
    const auto* b = bias ? get(name + ".bias", {out}) : nullptr;
    if (!w || (bias && !b))
        return false;
    output.resize(elements(rows, out));
    for (int t = 0; t < rows; ++t) {
        const auto* row = input.data() + elements(t, in);
        for (int i = 0; i < out; ++i)
            output[elements(t, out) + i] = dot(row, w + elements(i, in), in) + (b ? b[i] : 0);
    }
    return true;
}

namespace acoustic_detail {

bool transformer(const acoustic_weights& w, const std::string& p, transformer_config c, std::vector<float>& x, int rows,
                 int window, const acoustic_observer& observe, int threads, std::string& error) {
    error.clear();
    const bool valid_shape = rows > 0 && rows <= 1200 && c.width > 0 && c.width <= 1280;
    const bool valid_heads = c.heads > 0 && c.width % c.heads == 0 && (c.width / c.heads) % 4 == 0;
    const bool valid_layers = c.layers > 0 && c.layers <= 32 && c.inner > 0 && c.inner <= 5120;
    if (!valid_shape || !valid_heads || !valid_layers || threads <= 0 || x.size() != elements(rows, c.width) ||
        !finite(x)) {
        error = "invalid transformer dimensions or input";
        return false;
    }
    try {
        normalize(w, p + ".embed_norm", x, rows, c.width, threads);
        for (int i = 0; i < c.layers; ++i) {
            const std::string l = p + ".layers." + std::to_string(i);
            std::vector<float> normalized = x, y, ff;
            normalize(w, l + ".norm1", normalized, rows, c.width, threads);
            attention(w, l + ".attn", normalized, rows, c.width, c.heads, y, threads);
            residual(x, y);
            normalized = x;
            normalize(w, l + ".norm2", normalized, rows, c.width, threads);
            project(w, l + ".ffn.net.0", normalized, rows, c.width, c.inner, true, false, ff);
            core_parallel::for_each_chunk(rows, threads, [&](int begin, int end) {
                for (size_t j = elements(begin, c.inner); j < elements(end, c.inner); ++j)
                    ff[j] = 0.5f * ff[j] * (1.0f + std::erf(ff[j] * 0.7071067811865475f));
            });
            project(w, l + ".ffn.net.3", ff, rows, c.inner, c.width, true, false, y);
            residual(x, y);
            emit(observe, l, window, rows, c.width, x);
        }
        normalize(w, p + ".final_norm", x, rows, c.width, threads);
        emit(observe, p + ".final", window, rows, c.width, x);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

bool upsample(const acoustic_weights& weights, const std::vector<float>& x, int rows, int width,
              std::vector<float>& output, int threads) {
    output.clear();
    if (rows <= 0 || rows > 600 || width <= 0 || width > 1280 || threads <= 0 || x.size() != elements(rows, width) ||
        !finite(x))
        return false;
    const auto* w = weights.get("adapter.upsample.weight", {width, width, 2});
    const auto* b = weights.get("adapter.upsample.bias", {width});
    if (!w || !b)
        return false;
    output.resize(elements(rows * 2, width));
    // PyTorch ConvTranspose1d [in,out,kernel], stride == kernel == 2,
    // so no overlap between source time steps. Accumulate both phases.
    core_parallel::for_each_chunk(rows, threads, [&](int begin, int end) {
        std::vector<float> pair(2 * width);
        for (int t = begin; t < end; ++t) {
            std::fill(pair.begin(), pair.end(), 0.0f);
            for (int i = 0; i < width; ++i) {
                const auto* row = w + elements(i, 2 * width);
                const float v = x[elements(t, width) + i];
                for (int j = 0; j < 2 * width; ++j)
                    pair[j] += v * row[j];
            }
            for (int k = 0; k < 2; ++k)
                for (int o = 0; o < width; ++o)
                    output[elements(2 * t + k, width) + o] = pair[2 * o + k] + b[o];
        }
    });
    return finite(output);
}

bool log_softmax(std::vector<float>& x, int rows, int width) {
    if (rows <= 0 || width <= 0 || x.size() != elements(rows, width) || !finite(x))
        return false;
    for (int t = 0; t < rows; ++t)
        if (!softmax_row(x.data() + elements(t, width), width, true))
            return false;
    return finite(x);
}

} // namespace acoustic_detail

std::vector<ctc_window> acoustic_ctc_windows(int frames) {
    std::vector<ctc_window> windows;
    // 120 s frontend limit: at most 1500 encoder frames.
    if (frames <= 0 || frames > 1500)
        return windows;
    for (int start = 0; start < frames; start += 500) {
        const int end = std::min(frames, start + 500);
        windows.push_back({std::max(0, start - 50), std::min(frames, end + 50), start, end});
    }
    return windows;
}

bool acoustic_forward(const acoustic_weights& weights, const std::vector<float>& audio, acoustic_output& output,
                      std::string& error, const acoustic_observer& observe, int threads) {
    error.clear();
    output = {};
    if (threads <= 0) {
        error = "invalid thread count";
        return false;
    }
    try {
        const auto* win = require(weights, "frontend.window", {400});
        const auto* fb = require(weights, "frontend.fb", {1, 128, 257});
        frontend_output mel;
        if (!frontend(audio, std::vector<float>(win, win + 400), std::vector<float>(fb, fb + 128 * 257), mel))
            throw std::runtime_error("invalid acoustic frontend input");
        std::vector<float> states;
        for (int begin = 0, index = 0; begin < mel.valid_frames; begin += 3000, ++index) {
            const int count = std::min(3000, mel.valid_frames - begin);
            const int rows = (count + 7) / 8;
            std::vector<float> stacked, x;
            if (!stack_features(mel, begin, count, stacked))
                throw std::runtime_error("invalid feature stack");
            project(weights, "enc.pre_encode.proj", stacked, rows, 1024, acoustic_width, false, false, x);
            emit(observe, "enc.pre_encode", index, rows, acoustic_width, x);
            const acoustic_detail::transformer_config config{acoustic_width, 10, 5120, 32};
            if (!acoustic_detail::transformer(weights, "enc", config, x, rows, index, observe, threads, error))
                return false;
            states.insert(states.end(), x.begin(), x.end());
        }
        acoustic_output result;
        result.encoder_frames = int(states.size() / acoustic_width);
        const auto windows = acoustic_ctc_windows(result.encoder_frames);
        if (windows.empty())
            throw std::runtime_error("invalid encoder length");
        const auto* scale = require(weights, "adapter.residual_scale", {1});
        if (!std::isfinite(*scale))
            throw std::runtime_error("invalid adapter residual scale");
        for (size_t index = 0; index < windows.size(); ++index) {
            const auto& g = windows[index];
            std::vector<float> x(states.begin() + elements(g.left, acoustic_width),
                                 states.begin() + elements(g.right, acoustic_width));
            std::vector<float> hidden, logp;
            const int rows = 2 * (g.right - g.left);
            if (!acoustic_detail::upsample(weights, x, rows / 2, acoustic_width, hidden, threads))
                throw std::runtime_error("invalid adapter upsample");
            emit(observe, "adapter.upsample", int(index), rows, acoustic_width, hidden);
            x = hidden;
            const acoustic_detail::transformer_config config{acoustic_width, 16, 640, 2};
            const int window = int(index);
            const bool ok = acoustic_detail::transformer(weights, "adapter.block", config, x, rows, window, observe,
                                                         threads, error);
            if (!ok)
                return false;
            for (size_t j = 0; j < hidden.size(); ++j)
                hidden[j] += *scale * x[j];
            project(weights, "adapter.ctc", hidden, rows, acoustic_width, acoustic_vocab, true, true, logp);
            if (!acoustic_detail::log_softmax(logp, rows, acoustic_vocab))
                throw std::runtime_error("invalid adapter log probabilities");
            emit(observe, "adapter.ctc", int(index), rows, acoustic_vocab, logp);
            const int a = 2 * (g.core_begin - g.left), b = 2 * (g.core_end - g.left);
            result.hidden.insert(result.hidden.end(), hidden.begin() + elements(a, acoustic_width),
                                 hidden.begin() + elements(b, acoustic_width));
            result.log_probs.insert(result.log_probs.end(), logp.begin() + elements(a, acoustic_vocab),
                                    logp.begin() + elements(b, acoustic_vocab));
        }
        result.hidden_frames = 2 * result.encoder_frames;
        result.ctc_frames = std::min(result.hidden_frames, int((audio.size() + 639) / 640 + 1));
        result.log_probs.resize(elements(result.ctc_frames, acoustic_vocab));
        if (!acoustic_detail::log_softmax(result.log_probs, result.ctc_frames, acoustic_vocab))
            throw std::runtime_error("invalid final log probabilities");
        emit(observe, "hidden", 0, result.hidden_frames, acoustic_width, result.hidden);
        emit(observe, "log_probs", 0, result.ctc_frames, acoustic_vocab, result.log_probs);
        output = std::move(result);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

} // namespace nemotron_fa
