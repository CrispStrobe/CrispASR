#include "nemotron_fa_dense.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

namespace nemotron_fa {
namespace {

constexpr int mel_width = 80;
constexpr int width = 128;
constexpr int subpixel_width = 64;
constexpr int max_ticks = 12000;
constexpr int max_words = 3000;

size_t elements(int a, int b) {
    return size_t(a) * b;
}
bool finite(const std::vector<float>& data) {
    return std::all_of(data.begin(), data.end(), [](float v) { return std::isfinite(v); });
}
void gelu(std::vector<float>& data) {
    constexpr float inv_sqrt2 = 0.7071067811865475244f;
    for (float& x : data)
        x = (0.5f * x) * (1.0f + std::erf(x * inv_sqrt2));
}
bool project(const local_head_weights& weights, const std::string& name, const std::vector<float>& values,
             int rows, int in, int out, int kernel, std::vector<float>& result) {
    return weights.project(name + ".weight", name + ".bias", values, rows, in, out, kernel, result) &&
           result.size() == elements(rows, out) && finite(result);
}
void zero_padding(std::vector<float>& values, const std::vector<uint8_t>& mask, int channels) {
    for (size_t t = 0; t < mask.size(); ++t)
        if (!mask[t])
            std::fill_n(values.data() + t * channels, channels, 0.0f);
}
bool valid_dense(const hybrid_dense_input& input) {
    return input.ticks > 0 && input.ticks <= max_ticks && input.padded_ticks == (input.ticks + 3) / 4 * 4 &&
           input.words > 0 && input.words <= max_words && input.mel.size() == elements(input.padded_ticks, mel_width) &&
           input.hidden.size() == elements(input.padded_ticks / 4, local_context_width) &&
           input.context.size() == elements(input.words, local_context_width) &&
           input.valid.size() == size_t(input.padded_ticks) && finite(input.mel) && finite(input.hidden) &&
           finite(input.context) &&
           std::all_of(input.valid.begin(), input.valid.begin() + input.ticks, [](uint8_t v) { return v == 1; }) &&
           std::all_of(input.valid.begin() + input.ticks, input.valid.end(), [](uint8_t v) { return v == 0; });
}
} // namespace

bool make_hybrid_dense_input(const local_timeline& timeline, size_t audio_samples, const std::vector<float>& hidden,
                             int frames, const std::vector<word_cut>& cuts, const std::vector<ctc_label_span>& spans,
                             const std::vector<float>& mean, const std::vector<float>& stddev,
                             hybrid_dense_input& output, std::string& error) {
    output = {};
    error.clear();
    if (audio_samples == 0 || audio_samples > 16000u * 120u || timeline.origin != -40 ||
        timeline.rows != int((audio_samples + 159) / 160) + 81 ||
        timeline.values.size() != elements(timeline.rows, local_channels) ||
        frames <= 0 || frames > 3000 || hidden.size() < elements(frames, local_context_width) ||
        hidden.size() % local_context_width || cuts.empty() || cuts.size() > max_words ||
        spans.empty() || spans.size() > size_t(frames) || cuts.size() > spans.size() ||
        mean.size() != mel_width || stddev.size() != mel_width ||
        !finite(timeline.values) || !finite(hidden) || !finite(mean) || !finite(stddev) ||
        std::any_of(stddev.begin(), stddev.end(), [](float v) { return v <= 0.0f; })) {
        error = "invalid hybrid Dense input";
        return false;
    }
    int previous = 0;
    for (const auto& span : spans) {
        if (span.start < previous || span.end <= span.start || span.end > frames) {
            error = "invalid Dense original CTC path";
            return false;
        }
        previous = span.end;
    }
    int next = 0;
    for (const auto& cut : cuts) {
        if (cut.begin != next || cut.end <= cut.begin || cut.end > int(spans.size()) ||
            cut.first_content < cut.begin || cut.first_content >= cut.end) {
            error = "invalid Dense word cuts";
            return false;
        }
        next = cut.end;
    }
    if (next != int(spans.size())) {
        error = "incomplete Dense word cuts";
        return false;
    }
    hybrid_dense_input result;
    result.ticks = int((audio_samples + 159) / 160);
    result.padded_ticks = (result.ticks + 3) / 4 * 4;
    result.words = int(cuts.size());
    result.valid.assign(result.padded_ticks, 0);
    std::fill_n(result.valid.begin(), result.ticks, uint8_t(1));
    result.mel.assign(elements(result.padded_ticks, mel_width), 0.0f);
    for (int t = 0; t < result.ticks; ++t)
        for (int c = 0; c < mel_width; ++c) {
            const float m = round_float16(timeline.values[elements(t - timeline.origin, local_channels) + c]);
            const float normalized = (m - mean[c]) / stddev[c];
            if (!std::isfinite(normalized)) {
                error = "nonfinite Dense normalized mel";
                return false;
            }
            result.mel[elements(t, mel_width) + c] = round_bfloat16(std::clamp(normalized, -12.0f, 12.0f));
        }

    // Source live_q requires BF16 hidden before word means; keep the exact
    // storage rounding separate from the F32 neural diagnostic.
    std::vector<float> rounded(hidden.begin(), hidden.begin() + elements(frames, local_context_width));
    for (float& v : rounded)
        v = round_bfloat16(v);
    if (!finite(rounded)) {
        error = "nonfinite Dense rounded hidden states";
        return false;
    }
    result.hidden.resize(elements(result.padded_ticks / 4, local_context_width));
    for (int t = 0; t < result.padded_ticks / 4; ++t)
        std::copy_n(rounded.data() + elements(std::min(t, frames - 1), local_context_width), local_context_width,
                    result.hidden.data() + elements(t, local_context_width));
    result.context.assign(elements(result.words, local_context_width), 0.0f);
    for (int w = 0; w < result.words; ++w) {
        const int lo = spans[cuts[w].begin].start, hi = spans[cuts[w].end - 1].end;
        auto* ctx = result.context.data() + elements(w, local_context_width);
        for (int t = lo; t < hi; ++t)
            for (int c = 0; c < local_context_width; ++c)
                ctx[c] += rounded[elements(t, local_context_width) + c];
        for (int c = 0; c < local_context_width; ++c)
            ctx[c] = round_bfloat16(ctx[c] / (hi - lo));
    }
    if (!valid_dense(result)) {
        error = "invalid prepared Dense row";
        return false;
    }
    output = std::move(result);
    return true;
}

namespace dense_detail {
bool masked_group_norm(std::vector<float>& values, const std::vector<uint8_t>& valid, int channels, int groups) {
    if (valid.empty() || valid.size() > max_ticks || channels <= 0 || channels > width || groups <= 0 ||
        channels % groups || values.size() != valid.size() * channels || !finite(values) ||
        std::any_of(valid.begin(), valid.end(), [](uint8_t v) { return v > 1; }))
        return false;
    const int size = channels / groups;
    const double denominator = std::max<double>(1, std::count(valid.begin(), valid.end(), uint8_t(1)) * size);
    for (int g = 0; g < groups; ++g) {
        double mean = 0.0, var = 0.0;
        for (size_t t = 0; t < valid.size(); ++t)
            if (valid[t])
                for (int c = g * size; c < (g + 1) * size; ++c)
                    mean += values[t * channels + c];
        mean /= denominator;
        for (size_t t = 0; t < valid.size(); ++t)
            if (valid[t])
                for (int c = g * size; c < (g + 1) * size; ++c) {
                    const double delta = values[t * channels + c] - mean;
                    var += delta * delta;
                }
        const float inv = float(1.0 / std::sqrt(var / denominator + 1e-5));
        for (size_t t = 0; t < valid.size(); ++t)
            for (int c = g * size; c < (g + 1) * size; ++c) {
                auto& v = values[t * channels + c];
                v = valid[t] ? (v - float(mean)) * inv : 0.0f;
            }
    }
    return finite(values);
}
} // namespace dense_detail

bool hybrid_dense_forward_f32(const local_head_weights& weights, const hybrid_dense_input& input,
                              hybrid_dense_scores& output, std::string& error) {
    output = {};
    error.clear();
    if (!valid_dense(input)) {
        error = "invalid prepared Dense batch";
        return false;
    }
    try {
        const int t = input.padded_ticks;
        std::vector<float> mel, hidden, fused, x, conv, temp;
        if (!project(weights, "dense.mel", input.mel, t, mel_width, width, 1, mel) ||
            !project(weights, "dense.hidden", input.hidden, t / 4, local_context_width, subpixel_width * 4, 1,
                     hidden)) {
            error = "Dense input projection failed";
            return false;
        }
        fused.resize(elements(t, width + subpixel_width));
        for (int i = 0; i < t; ++i) {
            auto* p = fused.data() + elements(i, width + subpixel_width);
            std::copy_n(mel.data() + elements(i, width), width, p);
            std::copy_n(hidden.data() + elements(i, subpixel_width), subpixel_width, p + width);
        }
        if (!project(weights, "dense.fuse", fused, t, width + subpixel_width, width, 1, x)) {
            error = "Dense subpixel fusion failed";
            return false;
        }
        zero_padding(x, input.valid, width);
        for (int layer = 0; layer < 4; ++layer) {
            const int dilation = 1 << layer;
            // [out,in,kernel] is laid out as [out,in*kernel]. Each
            // physical time tick sees precisely the dilated padded input.
            conv.assign(elements(t, width * 5), 0.0f);
            for (int i = 0; i < t; ++i) {
                auto* patch = conv.data() + elements(i, width * 5);
                for (int k = 0; k < 5; ++k) {
                    const int at = i + (k - 2) * dilation;
                    if (at >= 0 && at < t)
                        for (int c = 0; c < width; ++c)
                            patch[c * 5 + k] = x[elements(at, width) + c];
                }
            }
            if (!project(weights, "dense.conv." + std::to_string(layer), conv, t, width, width, 5, temp) ||
                !dense_detail::masked_group_norm(temp, input.valid, width, 8)) {
                error = "Dense dilated convolution or normalization failed";
                return false;
            }
            for (size_t i = 0; i < x.size(); ++i)
                temp[i] += x[i];
            gelu(temp);
            zero_padding(temp, input.valid, width);
            x.swap(temp);
        }
        std::vector<float> global, keys, queries;
        if (!project(weights, "dense.out", x, t, width, 2, 1, global) ||
            !project(weights, "dense.k", x, t, width, 64, 1, keys) ||
            !project(weights, "dense.q", input.context, input.words, local_context_width, 64, 1, queries)) {
            error = "Dense output or word conditioning failed";
            return false;
        }
        hybrid_dense_scores result;
        result.ticks = input.ticks;
        result.words = input.words;
        result.global.assign(global.begin(), global.begin() + elements(input.ticks, 2));
        result.conditioned.resize(elements(input.words * 2, input.ticks));
        constexpr float scale = 0.1767766952966369f;
        for (int w = 0; w < input.words; ++w)
            for (int endpoint = 0; endpoint < 2; ++endpoint)
                for (int i = 0; i < input.ticks; ++i) {
                    const auto* q = queries.data() + elements(w, 64) + endpoint * 32;
                    const auto* k = keys.data() + elements(i, 64) + endpoint * 32;
                    float dot = 0.0f;
                    for (int c = 0; c < 32; ++c)
                        dot += q[c] * k[c];
                    result.conditioned[elements(w * 2 + endpoint, input.ticks) + i] = dot * scale;
                }
        if (!finite(result.global) || !finite(result.conditioned)) {
            error = "nonfinite Dense logits";
            return false;
        }
        output = std::move(result);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

bool hybrid_fusion_forward(const local_head_weights& weights, const hybrid_fusion_batch& input,
                           hybrid_fusion_method method, std::vector<float>& adaptive, std::vector<float>& times_ms,
                           std::vector<float>& probabilities, std::string& error) {
    adaptive.clear();
    times_ms.clear();
    probabilities.clear();
    error.clear();
    if ((input.endpoint != 0 && input.endpoint != 1) || input.words <= 0 || input.words > max_words ||
        input.features.size() != elements(input.words, 15) || !finite(input.features)) {
        error = "invalid hybrid Fusion feature input";
        return false;
    }
    const std::string prefix = input.endpoint == 0 ? "fusion.start.net." : "fusion.end.net.";
    std::vector<float> hidden, params, z = input.features;
    for (int w = 0; w < input.words; ++w)
        std::fill_n(z.data() + elements(w, 15) + 8, 4, 0.0f);
    if (!project(weights, prefix + "0", z, input.words, 15, 32, 1, hidden)) {
        error = "hybrid Fusion first layer failed";
        return false;
    }
    gelu(hidden);
    if (!project(weights, prefix + "2", hidden, input.words, 32, 4, 1, params) ||
        !hybrid_fusion_apply(input, params, method, times_ms, probabilities, error)) {
        if (error.empty())
            error = "hybrid Fusion output layer failed";
        return false;
    }
    adaptive = std::move(params);
    return true;
}

} // namespace nemotron_fa
