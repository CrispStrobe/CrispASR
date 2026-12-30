#include "nemotron_fa_heads.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace nemotron_fa {
namespace {

constexpr int start_width = 256;
constexpr int attention_heads = 8;
constexpr int attention_width = start_width / attention_heads;
constexpr int start_offsets = 33;
constexpr int end_width = 128;
constexpr int end_context_width = 96;
constexpr int max_batch = 64;

size_t elements(int a, int b) {
    return size_t(a) * b;
}
bool finite(const std::vector<float>& x) {
    return std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); });
}
bool mask(const std::vector<uint8_t>& x) {
    return std::all_of(x.begin(), x.end(), [](uint8_t v) { return v <= 1; });
}
bool projected(const local_head_weights& w, const std::string& name, const std::vector<float>& x,
               int rows, int in, int out, bool bias, std::vector<float>& y) {
    return w.project(name + ".weight", bias ? name + ".bias" : "", x, rows, in, out, 1, y) &&
           y.size() == elements(rows, out) && finite(y);
}
void gelu(std::vector<float>& x) {
    constexpr float inv_sqrt2 = 0.7071067811865475244f;
    for (float& v : x)
        v = (0.5f * v) * (1.0f + std::erf(v * inv_sqrt2));
}
void zero_mask(std::vector<float>& x, int width, const std::vector<uint8_t>& valid) {
    for (size_t r = 0; r < valid.size(); ++r)
        if (!valid[r])
            std::fill_n(x.data() + r * width, width, 0.0f);
}
bool valid_start(const start_features& x) {
    return x.words > 0 && x.words <= max_batch &&
           x.audio.size() == elements(x.words * local_start_frames, local_channels) &&
           x.context.size() == elements(x.words * 4, local_context_width) &&
           x.curves.size() == elements(x.words * local_start_frames, 2) &&
           x.audio_valid.size() == elements(x.words, local_start_frames) &&
           x.context_valid.size() == elements(x.words, 4) &&
           x.peak_rel_ms.size() == size_t(x.words) && x.centers_ms.size() == size_t(x.words) &&
           finite(x.audio) && finite(x.context) && finite(x.curves) && mask(x.audio_valid) && mask(x.context_valid);
}
bool valid_end(const end_features& x) {
    return x.words > 0 && x.words <= max_batch &&
           x.audio.size() == elements(x.words * local_end_frames, local_end_channels) &&
           x.context.size() == elements(x.words * 4, local_context_width) &&
           x.flux.size() == elements(x.words, local_end_frames) &&
           x.candidate_valid.size() == elements(x.words, local_end_offsets) &&
           x.centers_ms.size() == size_t(x.words) && x.lower_ms.size() == size_t(x.words) &&
           x.upper_ms.size() == size_t(x.words) && x.base_ms.size() == size_t(x.words) &&
           finite(x.audio) && finite(x.context) && finite(x.flux) && mask(x.candidate_valid);
}

bool norm(const local_head_weights& weights, const std::string& prefix, std::vector<float>& x, int rows) {
    const auto* scale = weights.get(prefix + ".weight", {start_width});
    const auto* bias = weights.get(prefix + ".bias", {start_width});
    if (!scale || !bias)
        return false;
    for (int r = 0; r < rows; ++r) {
        auto* p = x.data() + elements(r, start_width);
        double mean = 0.0, sum = 0.0;
        for (int c = 0; c < start_width; ++c)
            mean += p[c];
        mean /= start_width;
        for (int c = 0; c < start_width; ++c) {
            const double delta = p[c] - mean;
            sum += delta * delta;
        }
        const float inv = float(1.0 / std::sqrt(sum / start_width + 1e-5));
        for (int c = 0; c < start_width; ++c)
            p[c] = (p[c] - float(mean)) * inv * scale[c] + bias[c];
    }
    return finite(x);
}

// Weighted expectation with a stable max-subtracted softmax.
bool expectation(const float* logits, const uint8_t* valid, int count, int first, float step, float& value) {
    float maximum = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < count; ++i)
        if (valid[i])
            maximum = std::max(maximum, logits[i]);
    if (!std::isfinite(maximum))
        return false;
    float sum = 0.0f, weighted = 0.0f;
    for (int i = 0; i < count; ++i) {
        if (!valid[i])
            continue;
        const float p = std::exp(logits[i] - maximum);
        sum += p;
        weighted += p * (float(first + i) * step);
    }
    value = weighted / sum;
    return std::isfinite(value);
}
} // namespace

namespace head_detail {
bool convolution(const local_head_weights& weights, const std::string& prefix, const std::vector<float>& input,
                 int words, int frames, int in, int out, int kernel, int dilation,
                 std::vector<float>& output) {
    output.clear();
    if (words <= 0 || words > max_batch || frames <= 0 || frames > local_end_frames ||
        in <= 0 || in > start_width || out <= 0 || out > start_width ||
        kernel <= 0 || kernel > 5 || kernel % 2 == 0 || dilation <= 0 || dilation > 2 ||
        input.size() != elements(words * frames, in) || !finite(input))
        return false;
    const int width = in * kernel;
    std::vector<float> patches(elements(words * frames, width), 0.0f);
    const int pad = (kernel / 2) * dilation;
    for (int b = 0; b < words; ++b)
        for (int t = 0; t < frames; ++t) {
            auto* p = patches.data() + elements(b * frames + t, width);
            for (int k = 0; k < kernel; ++k) {
                const int at = t + k * dilation - pad;
                if (at < 0 || at >= frames)
                    continue;
                const auto* src = input.data() + elements(b * frames + at, in);
                for (int c = 0; c < in; ++c)
                    p[c * kernel + k] = src[c];
            }
        }
    return weights.project(prefix + ".weight", prefix + ".bias", patches, words * frames, in, out, kernel, output) &&
           output.size() == elements(words * frames, out) && finite(output);
}

bool attention(const local_head_weights& weights, const std::string& prefix, const std::vector<float>& query,
               const std::vector<float>& values, const std::vector<uint8_t>& valid,
               int words, int frames, std::vector<float>& output) {
    output.clear();
    if (words <= 0 || words > max_batch || frames <= 0 || frames > local_start_frames ||
        query.size() != elements(words, start_width) || values.size() != elements(words * frames, start_width) ||
        valid.size() != elements(words, frames) || !finite(query) || !finite(values) || !mask(valid))
        return false;
    std::vector<float> qp, kv;
    if (!weights.project(prefix + ".in_proj_weight", prefix + ".in_proj_bias", query, words, start_width,
                         3 * start_width, 1, qp) ||
        !weights.project(prefix + ".in_proj_weight", prefix + ".in_proj_bias", values, words * frames,
                         start_width, 3 * start_width, 1, kv) ||
        qp.size() != elements(words, 3 * start_width) || kv.size() != elements(words * frames, 3 * start_width) ||
        !finite(qp) || !finite(kv))
        return false;
    std::vector<float> mixed(elements(words, start_width), 0.0f);
    std::vector<uint8_t> nonempty(words, 0);
    constexpr float scale = 0.1767766952966369f; // 1/sqrt(32)
    for (int w = 0; w < words; ++w) {
        const auto* allowed = valid.data() + elements(w, frames);
        if (std::none_of(allowed, allowed + frames, [](uint8_t b) { return b != 0; }))
            continue;
        nonempty[w] = 1;
        for (int h = 0; h < attention_heads; ++h) {
            const auto* q = qp.data() + elements(w, 3 * start_width) + h * attention_width;
            float scores[local_start_frames] = {};
            float maximum = -std::numeric_limits<float>::infinity();
            for (int t = 0; t < frames; ++t) {
                if (!allowed[t])
                    continue;
                const auto* k = kv.data() + elements(w * frames + t, 3 * start_width) +
                                start_width + h * attention_width;
                float dot = 0.0f;
                for (int c = 0; c < attention_width; ++c)
                    dot += q[c] * k[c];
                scores[t] = dot * scale;
                maximum = std::max(maximum, scores[t]);
            }
            float denominator = 0.0f;
            for (int t = 0; t < frames; ++t)
                if (allowed[t]) {
                    scores[t] = std::exp(scores[t] - maximum);
                    denominator += scores[t];
                }
            auto* target = mixed.data() + elements(w, start_width) + h * attention_width;
            for (int t = 0; t < frames; ++t) {
                if (!allowed[t])
                    continue;
                const float p = scores[t] / denominator;
                const auto* v = kv.data() + elements(w * frames + t, 3 * start_width) +
                                2 * start_width + h * attention_width;
                for (int c = 0; c < attention_width; ++c)
                    target[c] += p * v[c];
            }
        }
    }
    if (!projected(weights, prefix + ".out_proj", mixed, words, start_width, start_width, true, output))
        return false;
    zero_mask(output, start_width, nonempty);
    return true;
}
} // namespace head_detail

bool start_head_forward(const local_head_weights& weights, const start_features& prepared, start_logits& output,
                        std::string& error) {
    output = {};
    error.clear();
    if (!valid_start(prepared)) {
        error = "invalid START head batch";
        return false;
    }
    int words = prepared.words;
    std::vector<float> context = prepared.context, projected_context, query, temp;
    for (int w = 0; w < words; ++w)
        if (!prepared.context_valid[w * 4]) {
            error = "START context anchor is missing";
            return false;
        }
    zero_mask(context, local_context_width, prepared.context_valid);
    if (!projected(weights, "start.context_projection", context, words * 4, local_context_width,
                   start_width, true, projected_context)) {
        error = "START context projection failed";
        return false;
    }
    std::vector<float> anchor(elements(words, start_width));
    for (int w = 0; w < words; ++w)
        std::copy_n(projected_context.data() + elements(w * 4, start_width), start_width,
                    anchor.data() + elements(w, start_width));
    if (!head_detail::attention(weights, "start.context_attention", anchor, projected_context, prepared.context_valid,
                                words, 4, query)) {
        error = "START context attention failed";
        return false;
    }
    std::vector<float> peaks(words);
    for (int w = 0; w < words; ++w)
        peaks[w] = std::clamp(prepared.peak_rel_ms[w] / 160.0f, -2.0f, 2.0f);
    if (!projected(weights, "start.peak_projection", peaks, words, 1, start_width, false, temp)) {
        error = "START peak projection failed";
        return false;
    }
    for (size_t i = 0; i < query.size(); ++i)
        query[i] += temp[i];
    int width = local_channels + 2;
    std::vector<float> central(elements(words * local_start_frames, width));
    for (int r = 0; r < words * local_start_frames; ++r) {
        auto* p = central.data() + elements(r, width);
        std::copy_n(prepared.audio.data() + elements(r, local_channels), local_channels, p);
        std::copy_n(prepared.curves.data() + elements(r, 2), 2, p + local_channels);
    }
    zero_mask(central, width, prepared.audio_valid);
    for (int layer = 0; layer < 4; ++layer) {
        if (!head_detail::convolution(weights, "start.audio." + std::to_string(layer * 3), central, words,
                                      local_start_frames, width, start_width, 5, 1, temp)) {
            error = "START audio convolution failed";
            return false;
        }
        // Eval dropout is identity; PyTorch masks after conv, GELU, and dropout.
        zero_mask(temp, start_width, prepared.audio_valid);
        gelu(temp);
        zero_mask(temp, start_width, prepared.audio_valid);
        central.swap(temp);
        width = start_width;
    }
    for (int layer = 0; layer < 3; ++layer) {
        if (!head_detail::attention(weights, "start.audio_attention." + std::to_string(layer), query, central,
                                    prepared.audio_valid, words, local_start_frames, temp)) {
            error = "START audio attention failed";
            return false;
        }
        for (size_t i = 0; i < query.size(); ++i)
            query[i] += temp[i];
    }
    std::vector<float> activity_query, offset_query;
    const auto* activity_bias = weights.get("start.activity_bias", {1});
    const auto* offset_bias = weights.get("start.offset_bias", {start_offsets});
    if (!activity_bias || !offset_bias || !norm(weights, "start.query_norm", query, words) ||
        !projected(weights, "start.activity_query", query, words, start_width, start_width, false, activity_query) ||
        !projected(weights, "start.offset_query", query, words, start_width, start_width, false, offset_query)) {
        error = "START scoring projection failed";
        return false;
    }
    start_logits result;
    result.activity.resize(elements(words, local_start_frames));
    result.offsets.resize(elements(words, start_offsets));
    for (int w = 0; w < words; ++w)
        for (int t = 0; t < local_start_frames; ++t) {
            const auto* frame = central.data() + elements(w * local_start_frames + t, start_width);
            float a = 0.0f, o = 0.0f;
            for (int c = 0; c < start_width; ++c) {
                a += frame[c] * activity_query[elements(w, start_width) + c];
                if (t >= 8 && t < 41)
                    o += frame[c] * offset_query[elements(w, start_width) + c];
            }
            result.activity[elements(w, local_start_frames) + t] = a / 16.0f + *activity_bias;
            if (t >= 8 && t < 41)
                result.offsets[elements(w, start_offsets) + t - 8] = o / 16.0f + offset_bias[t - 8];
        }
    if (!finite(result.activity) || !finite(result.offsets)) {
        error = "nonfinite START logits";
        return false;
    }
    output = std::move(result);
    return true;
}

bool end_head_forward(const local_head_weights& weights, const end_features& features, std::vector<float>& logits,
                      std::string& error) {
    logits.clear();
    error.clear();
    if (!valid_end(features)) {
        error = "invalid END head batch";
        return false;
    }
    const auto* mean = weights.get("end.mean", {local_channels});
    const auto* stddev = weights.get("end.std", {local_channels});
    const auto* bias = weights.get("end.bias", {local_end_offsets});
    if (!mean || !stddev || !bias) {
        error = "missing END normalizer or bias";
        return false;
    }
    for (int c = 0; c < local_channels; ++c)
        if (!std::isfinite(mean[c]) || !std::isfinite(stddev[c]) || stddev[c] <= 0.0f) {
            error = "invalid END normalizer";
            return false;
        }
    int words = features.words, width = local_end_channels;
    std::vector<float> x = features.audio, temp;
    for (int row = 0; row < words * local_end_frames; ++row) {
        auto* p = x.data() + elements(row, width);
        p[82] = features.flux[row];
        for (int c = 0; c < local_channels; ++c)
            p[c] = (p[c] - mean[c]) / stddev[c];
        for (int c = 0; c < 94; ++c)
            p[c] *= p[97];
    }
    for (int layer = 0; layer < 3; ++layer) {
        if (!head_detail::convolution(weights, "end.net." + std::to_string(layer * 2), x, words,
                                      local_end_frames, width, end_width, 5, layer == 2 ? 2 : 1, temp)) {
            error = "END audio convolution failed";
            return false;
        }
        gelu(temp);
        x.swap(temp);
        width = end_width;
    }
    std::vector<float> context;
    if (!projected(weights, "end.context.0", features.context, words * 4, local_context_width, end_context_width,
                   true, context)) {
        error = "END context projection failed";
        return false;
    }
    gelu(context);
    constexpr int score_width = end_width + 4 * end_context_width;
    std::vector<float> scores(elements(words * local_end_offsets, score_width));
    for (int w = 0; w < words; ++w)
        for (int t = 0; t < local_end_offsets; ++t) {
            auto* p = scores.data() + elements(w * local_end_offsets + t, score_width);
            std::copy_n(x.data() + elements(w * local_end_frames + t + 8, end_width), end_width, p);
            std::copy_n(context.data() + elements(w * 4, end_context_width), 4 * end_context_width, p + end_width);
        }
    if (!projected(weights, "end.score.0", scores, words * local_end_offsets, score_width, end_width, true, temp)) {
        error = "END score projection failed";
        return false;
    }
    gelu(temp);
    std::vector<float> result;
    if (!projected(weights, "end.score.3", temp, words * local_end_offsets, end_width, 1, true, result)) {
        error = "END score output failed";
        return false;
    }
    for (int w = 0; w < words; ++w)
        for (int t = 0; t < local_end_offsets; ++t)
            result[elements(w, local_end_offsets) + t] += bias[t];
    if (!finite(result)) {
        error = "nonfinite END logits";
        return false;
    }
    logits = std::move(result);
    return true;
}

bool decode_start_logits(const start_features& batch, const start_logits& logits, std::vector<double>& starts,
                         std::string& error) {
    starts.clear();
    error.clear();
    if (!valid_start(batch) || logits.offsets.size() != elements(batch.words, start_offsets) ||
        !finite(logits.offsets)) {
        error = "invalid START logits or batch";
        return false;
    }
    std::vector<double> result;
    for (int w = 0; w < batch.words; ++w) {
        uint8_t valid[start_offsets] = {};
        for (int t = 6; t <= 26; ++t)
            valid[t] = batch.audio_valid[elements(w, local_start_frames) + t + 8];
        float shift = 0.0f;
        if (!expectation(logits.offsets.data() + elements(w, start_offsets), valid, start_offsets, -16, 0.01f,
                         shift)) {
            error = "empty physical START offset mask";
            return false;
        }
        result.push_back(batch.centers_ms[w] / 1000.0 + shift);
    }
    starts = std::move(result);
    return true;
}

bool decode_end_logits(const end_features& batch, const std::vector<float>& logits, std::vector<double>& ends,
                       std::string& error) {
    ends.clear();
    error.clear();
    if (!valid_end(batch) || logits.size() != elements(batch.words, local_end_offsets) || !finite(logits)) {
        error = "invalid END logits or batch";
        return false;
    }
    std::vector<double> result;
    for (int w = 0; w < batch.words; ++w) {
        if (!std::isfinite(batch.lower_ms[w]) || !std::isfinite(batch.upper_ms[w]) ||
            !std::isfinite(batch.base_ms[w]) || batch.lower_ms[w] > batch.upper_ms[w]) {
            error = "invalid END candidate bounds";
            return false;
        }
        const auto* valid = batch.candidate_valid.data() + elements(w, local_end_offsets);
        float shift = 0.0f;
        double value = batch.base_ms[w];
        if (std::any_of(valid, valid + local_end_offsets, [](uint8_t b) { return b != 0; })) {
            if (!expectation(logits.data() + elements(w, local_end_offsets), valid, local_end_offsets, -12,
                             10.0f, shift)) {
                error = "invalid END offset expectation";
                return false;
            }
            value = batch.centers_ms[w] + double(shift);
        }
        result.push_back(std::clamp(value, batch.lower_ms[w], batch.upper_ms[w]) / 1000.0);
    }
    ends = std::move(result);
    return true;
}
} // namespace nemotron_fa
