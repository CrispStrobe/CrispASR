#include "nemotron_fa_hybrid.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace nemotron_fa {
namespace {

constexpr int start_candidates = 33;
constexpr int end_candidates = 61;
constexpr int max_frames = 3000;
constexpr int max_words = 3000;
constexpr int max_ticks = 12000;
constexpr size_t max_cells = 64000000;

template <typename T> bool finite(const std::vector<T>& data) {
    return std::all_of(data.begin(), data.end(), [](T v) { return std::isfinite(v); });
}
bool mask_values(const std::vector<uint8_t>& data) {
    return std::all_of(data.begin(), data.end(), [](uint8_t v) { return v <= 1; });
}
size_t elements(int a, int b) {
    return size_t(a) * b;
}
bool dense_valid(const hybrid_dense_scores& dense) {
    return dense.words > 0 && dense.words <= max_words && dense.ticks > 0 && dense.ticks <= max_ticks &&
           dense.global.size() == elements(dense.ticks, 2) &&
           dense.conditioned.size() == elements(dense.words * 2, dense.ticks) &&
           finite(dense.global) && finite(dense.conditioned);
}
float dense_value(const hybrid_dense_scores& dense, int word, int endpoint, int tick) {
    return dense.global[elements(tick, 2) + endpoint] +
           dense.conditioned[elements(word * 2 + endpoint, dense.ticks) + tick];
}
double interpolate(const float* values, int n, double position) {
    if (position <= 0.0)
        return values[0];
    if (position >= n - 1)
        return values[n - 1];
    const int lo = int(std::floor(position));
    const double delta = position - lo;
    return double(values[lo]) + delta * (double(values[lo + 1]) - values[lo]);
}
bool softmax(const float* scores, const uint8_t* valid, int count, float* probabilities) {
    float maximum = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < count; ++i)
        if (valid[i])
            maximum = std::max(maximum, scores[i]);
    if (!std::isfinite(maximum))
        return false;
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        probabilities[i] = valid[i] ? std::exp(scores[i] - maximum) : 0.0f;
        sum += probabilities[i];
    }
    if (!std::isfinite(sum) || sum <= 0.0f)
        return false;
    for (int i = 0; i < count; ++i)
        probabilities[i] /= sum;
    return true;
}
bool valid_cuts(const std::vector<int>& ids, const std::vector<word_cut>& cuts, int vocab, int blank, int frames) {
    if (ids.empty() || cuts.empty() || ids.size() > size_t(frames) || cuts.size() > ids.size())
        return false;
    size_t minimum = 0;
    int previous = -1;
    for (int id : ids) {
        if (id < 0 || id >= vocab || id == blank)
            return false;
        minimum += id == previous ? 2 : 1;
        previous = id;
    }
    if (minimum > size_t(frames))
        return false;
    int next = 0;
    for (const auto& cut : cuts) {
        if (cut.begin != next || cut.end <= cut.begin || cut.end > int(ids.size()) ||
            cut.first_content < cut.begin || cut.first_content >= cut.end)
            return false;
        next = cut.end;
    }
    return next == int(ids.size());
}
template <typename T> void normalize(const T* values, const uint8_t* valid, int count, float* output) {
    T maximum = -std::numeric_limits<T>::infinity();
    for (int i = 0; i < count; ++i)
        maximum = std::max(maximum, valid[i] ? values[i] : T(-1e9));
    for (int i = 0; i < count; ++i) {
        const T x = (valid[i] ? values[i] : T(-1e9)) - maximum;
        output[i] = float(std::clamp(x, T(-24), T(0)));
    }
}
bool moments(const float* scores, const uint8_t* valid, const double* relative, int count, float* output) {
    float probabilities[end_candidates] = {};
    if (!softmax(scores, valid, count, probabilities))
        return false;
    double mean = 0.0, variance = 0.0;
    float entropy = 0.0f, peak = 0.0f;
    for (int i = 0; i < count; ++i)
        mean += double(probabilities[i]) * relative[i];
    for (int i = 0; i < count; ++i) {
        const double delta = relative[i] - mean;
        const float p = probabilities[i];
        variance += double(p) * delta * delta;
        entropy -= p * std::log(std::max(p, 1e-12f));
        peak = std::max(peak, p);
    }
    output[0] = float(mean);
    output[1] = float(std::sqrt(variance));
    output[2] = entropy / float(std::log(double(count)));
    output[3] = peak;
    return true;
}
bool fusion_valid(const hybrid_fusion_batch& b) {
    return (b.endpoint == 0 || b.endpoint == 1) && b.words > 0 && b.words <= max_words &&
           b.candidates == (b.endpoint == 0 ? start_candidates : end_candidates) &&
           b.local.size() == elements(b.words, b.candidates) && b.dense.size() == b.local.size() &&
           b.features.size() == elements(b.words, 15) && b.valid.size() == b.local.size() &&
           b.bad.size() == size_t(b.words) && b.times.size() == b.local.size() &&
           b.lower.size() == size_t(b.words) && b.upper.size() == size_t(b.words) &&
           b.fallback.size() == size_t(b.words) && finite(b.local) && finite(b.dense) && finite(b.features) &&
           finite(b.times) && finite(b.lower) && finite(b.upper) && finite(b.fallback) &&
           mask_values(b.valid) && mask_values(b.bad);
}
} // namespace

bool hybrid_dense_at(const hybrid_dense_scores& dense, int endpoint, int candidates,
                     const std::vector<double>& times_ms, std::vector<double>& output, std::string& error) {
    output.clear();
    error.clear();
    if (!dense_valid(dense) || (endpoint != 0 && endpoint != 1) || candidates <= 0 || candidates > end_candidates ||
        times_ms.size() != elements(dense.words, candidates) || !finite(times_ms)) {
        error = "invalid Dense interpolation inputs";
        return false;
    }
    std::vector<double> result(times_ms.size());
    std::vector<float> combined(dense.ticks);
    for (int w = 0; w < dense.words; ++w) {
        for (int t = 0; t < dense.ticks; ++t)
            combined[t] = dense_value(dense, w, endpoint, t);
        if (!finite(combined)) {
            error = "nonfinite conditioned Dense scores";
            return false;
        }
        for (int i = 0; i < candidates; ++i)
            result[elements(w, candidates) + i] =
                interpolate(combined.data(), dense.ticks, times_ms[elements(w, candidates) + i] / 10.0);
    }
    output = std::move(result);
    return true;
}

bool hybrid_boundary_scores(const hybrid_dense_scores& dense, int frames, const std::vector<int>& centers_ms,
                            const std::vector<float>& start_logits, const std::vector<uint8_t>& start_valid,
                            std::vector<double>& output, std::string& error) {
    output.clear();
    error.clear();
    if (!dense_valid(dense) || frames <= 0 || frames > max_frames || centers_ms.size() != size_t(dense.words) ||
        start_logits.size() != elements(dense.words, start_candidates) || start_valid.size() != start_logits.size() ||
        !finite(start_logits) || !mask_values(start_valid)) {
        error = "invalid hybrid boundary score inputs";
        return false;
    }
    std::vector<double> result(elements(dense.words, frames + 1));
    for (int w = 0; w < dense.words; ++w) {
        if (centers_ms[w] < 0 || centers_ms[w] >= frames * 40 || centers_ms[w] % 40) {
            error = "invalid hybrid coarse START center";
            return false;
        }
        float probabilities[start_candidates] = {}, bonus[start_candidates] = {};
        if (!softmax(start_logits.data() + elements(w, start_candidates),
                     start_valid.data() + elements(w, start_candidates), start_candidates, probabilities)) {
            error = "empty hybrid START candidate mask";
            return false;
        }
        const float peak = *std::max_element(probabilities, probabilities + start_candidates);
        for (int i = 0; i < start_candidates; ++i)
            bonus[i] = std::log1p(4.0f * probabilities[i] / std::max(peak, 1e-12f));
        for (int t = 0; t <= frames; ++t) {
            float potential = -std::numeric_limits<float>::infinity();
            for (int delta = -1; delta <= 1; ++delta)
                potential = std::max(potential, dense_value(dense, w, 0, std::clamp(t * 4 + delta, 0, dense.ticks - 1)));
            const double index = (t * 40.0 - (centers_ms[w] - 160)) / 10.0;
            const double local = index < 0 || index > start_candidates - 1 ? 0.0
                                 : interpolate(bonus, start_candidates, index);
            result[elements(w, frames + 1) + t] = .5 * (double(potential) + local);
        }
    }
    if (!finite(result)) {
        error = "nonfinite hybrid boundary scores";
        return false;
    }
    output = std::move(result);
    return true;
}

bool hybrid_ctc_path(const std::vector<float>& log_probs, int frames, int vocab, int blank,
                     const std::vector<int>& ids, const std::vector<word_cut>& cuts,
                     const std::vector<double>& boundary_scores, std::vector<ctc_label_span>& spans,
                     std::string& error) {
    spans.clear();
    error.clear();
    if (frames <= 0 || frames > max_frames || vocab <= 1 || vocab > 30000 || blank < 0 || blank >= vocab ||
        log_probs.size() != elements(frames, vocab) || !valid_cuts(ids, cuts, vocab, blank, frames) ||
        size_t(frames) > max_cells / (2 * ids.size() + 1) ||
        boundary_scores.size() != elements(int(cuts.size()), frames + 1) ||
        !finite(log_probs) || !finite(boundary_scores)) {
        error = "invalid or infeasible hybrid CTC input";
        return false;
    }
    const int states = int(2 * ids.size() + 1);
    std::vector<int> labels(states, blank), entry(states, -1), owner(states, -1);
    std::vector<double> penalty(cuts.size());
    for (size_t i = 0; i < ids.size(); ++i)
        labels[2 * i + 1] = ids[i];
    for (size_t w = 0; w < cuts.size(); ++w) {
        const int first = cuts[w].first_content, last = cuts[w].end - 1;
        entry[2 * first + 1] = int(w);
        for (int i = first; i < last; ++i)
            owner[2 * i + 2] = int(w);
        penalty[w] = std::clamp(.5 * std::sqrt(2.0 / (last - first + 1)), .25, 1.0);
    }
    auto bonus = [&](int state, int frame) {
        return entry[state] < 0 ? 0.0 : boundary_scores[elements(entry[state], frames + 1) + frame];
    };
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> previous(states, -inf), next(states, -inf);
    std::vector<uint8_t> back(elements(frames, states), 0);
    previous[0] = log_probs[blank];
    previous[1] = double(log_probs[ids[0]]) + bonus(1, 0);
    for (int t = 1; t < frames; ++t) {
        for (int u = 0; u < states; ++u) {
            double best = previous[u];
            uint8_t step = 0;
            const double a = bonus(u, t);
            // Strict comparisons preserve source tie order: stay > step > skip.
            if (u > 0 && previous[u - 1] + a > best) {
                best = previous[u - 1] + a;
                step = 1;
            }
            if (u >= 3 && (u & 1) && labels[u] != labels[u - 2] && previous[u - 2] + a > best) {
                best = previous[u - 2] + a;
                step = 2;
            }
            double emission = log_probs[elements(t, vocab) + labels[u]];
            if (owner[u] >= 0)
                emission -= penalty[owner[u]];
            next[u] = best + emission;
            back[elements(t, states) + u] = step;
        }
        previous.swap(next);
    }
    int u = previous[states - 1] >= previous[states - 2] ? states - 1 : states - 2;
    if (!std::isfinite(previous[u])) {
        error = "infeasible hybrid CTC path";
        return false;
    }
    std::vector<ctc_label_span> result(ids.size(), {-1, -1});
    for (int t = frames - 1; t >= 0; --t) {
        if (u & 1) {
            auto& span = result[u / 2];
            span.start = t;
            if (span.end < 0)
                span.end = t + 1;
        }
        if (t)
            u -= back[elements(t, states) + u];
    }
    int last_end = 0;
    for (const auto& span : result) {
        if (span.start < last_end || span.end <= span.start || span.end > frames) {
            error = "incomplete hybrid CTC traceback";
            return false;
        }
        last_end = span.end;
    }
    spans = std::move(result);
    return true;
}

bool hybrid_fusion_features(int endpoint, int words, const std::vector<float>& local_logits,
                            const std::vector<double>& dense_logits, const std::vector<uint8_t>& valid,
                            const std::vector<double>& times_ms, const std::vector<double>& raw_start_ms,
                            const std::vector<double>& raw_end_ms, const std::vector<double>& lower_ms,
                            const std::vector<double>& upper_ms, const std::vector<double>& fallback_ms,
                            hybrid_fusion_batch& output, std::string& error) {
    output = {};
    error.clear();
    if ((endpoint != 0 && endpoint != 1) || words <= 0 || words > max_words) {
        error = "invalid hybrid Fusion endpoint or word count";
        return false;
    }
    const int k = endpoint == 0 ? start_candidates : end_candidates;
    const size_t count = elements(words, k);
    if (local_logits.size() != count || dense_logits.size() != count || valid.size() != count ||
        times_ms.size() != count || raw_start_ms.size() != size_t(words) || raw_end_ms.size() != size_t(words) ||
        lower_ms.size() != size_t(words) || upper_ms.size() != size_t(words) || fallback_ms.size() != size_t(words) ||
        !finite(local_logits) || !finite(dense_logits) || !finite(times_ms) || !finite(raw_start_ms) ||
        !finite(raw_end_ms) || !finite(lower_ms) || !finite(upper_ms) || !finite(fallback_ms) || !mask_values(valid)) {
        error = "invalid hybrid Fusion inputs";
        return false;
    }
    hybrid_fusion_batch result;
    result.endpoint = endpoint;
    result.words = words;
    result.candidates = k;
    result.local.resize(count);
    result.dense.resize(count);
    result.features.assign(elements(words, 15), 0.0f);
    result.valid = valid;
    result.bad.resize(words);
    result.times.assign(times_ms.begin(), times_ms.end());
    result.lower.assign(lower_ms.begin(), lower_ms.end());
    result.upper.assign(upper_ms.begin(), upper_ms.end());
    result.fallback.assign(fallback_ms.begin(), fallback_ms.end());
    for (int w = 0; w < words; ++w) {
        if (raw_start_ms[w] > raw_end_ms[w] || lower_ms[w] > upper_ms[w]) {
            error = "invalid hybrid Fusion physical bounds";
            return false;
        }
        const size_t index = elements(w, k);
        auto* allowed = result.valid.data() + index;
        const bool bad = std::none_of(allowed, allowed + k, [](uint8_t v) { return v != 0; });
        result.bad[w] = bad;
        if (bad)
            allowed[0] = 1;
        auto* l = result.local.data() + index;
        auto* d = result.dense.data() + index;
        normalize(local_logits.data() + index, allowed, k, l);
        normalize(dense_logits.data() + index, allowed, k, d);
        double relative[end_candidates] = {};
        const double origin = endpoint == 0 ? raw_start_ms[w] : raw_end_ms[w] + 140.0;
        for (int i = 0; i < k; ++i)
            relative[i] = (times_ms[index + i] - origin) / 100.0;
        auto* features = result.features.data() + elements(w, 15);
        if (!moments(l, allowed, relative, k, features) || !moments(d, allowed, relative, k, features + 4)) {
            error = "invalid hybrid Fusion moments";
            return false;
        }
        features[12] = float(std::clamp((upper_ms[w] - lower_ms[w]) / 500.0, 0.0, 4.0));
        features[13] = float(std::clamp((raw_end_ms[w] - raw_start_ms[w]) / 500.0, 0.0, 4.0));
        features[14] = float(std::count(allowed, allowed + k, uint8_t(1))) / k;
    }
    if (!fusion_valid(result)) {
        error = "nonfinite hybrid Fusion features";
        return false;
    }
    output = std::move(result);
    return true;
}

bool hybrid_fusion_apply(const hybrid_fusion_batch& batch, const std::vector<float>& a, hybrid_fusion_method method,
                         std::vector<float>& times_ms, std::vector<float>& probabilities, std::string& error) {
    times_ms.clear();
    probabilities.clear();
    error.clear();
    if (!fusion_valid(batch) || a.size() != elements(batch.words, 4) || !finite(a) ||
        (method != hybrid_fusion_method::mean && method != hybrid_fusion_method::median)) {
        error = "invalid hybrid Fusion batch or adaptive parameters";
        return false;
    }
    std::vector<float> result(batch.words), probs(batch.local.size());
    const int k = batch.candidates;
    for (int w = 0; w < batch.words; ++w) {
        if (batch.lower[w] > batch.upper[w]) {
            error = "invalid hybrid Fusion clamp bounds";
            return false;
        }
        const auto* params = a.data() + elements(w, 4);
        const float alpha = (batch.endpoint == 0 ? 1.0f / .7f : 1.0f) * std::exp(.7f * std::tanh(params[0]));
        const float beta = (batch.endpoint == 0 ? .25f : 2.0f) * std::exp(1.2f * std::tanh(params[1]));
        const float bias = (batch.endpoint == 0 ? 0.0f : 10.0f) + 20.0f * std::tanh(params[3]);
        const size_t index = elements(w, k);
        float scores[end_candidates] = {};
        for (int i = 0; i < k; ++i)
            scores[i] = alpha * batch.local[index + i] + beta * batch.dense[index + i];
        auto* p = probs.data() + index;
        // The source uses -1e4 for masked logits; with the clipped normal
        // scores and bounded adaptive scales these exponentials are zero.
        if (!softmax(scores, batch.valid.data() + index, k, p)) {
            error = "invalid hybrid Fusion distribution";
            return false;
        }
        float value = 0.0f;
        if (method == hybrid_fusion_method::mean) {
            for (int i = 0; i < k; ++i)
                value += p[i] * batch.times[index + i];
        } else {
            float cdf = 0.0f;
            for (int i = 0; i < k; ++i) {
                cdf += p[i];
                if (cdf >= .5f) {
                    value = batch.times[index + i];
                    break;
                }
            }
        }
        if (batch.bad[w])
            value = batch.fallback[w];
        result[w] = std::clamp(value + bias, batch.lower[w], batch.upper[w]);
    }
    if (!finite(result) || !finite(probs)) {
        error = "nonfinite hybrid Fusion prediction";
        return false;
    }
    times_ms = std::move(result);
    probabilities = std::move(probs);
    return true;
}

bool hybrid_exact_end_bounds(const std::vector<double>& repaired_starts_ms, const std::vector<float>& predicted_ends_ms,
                             const std::vector<double>& lower_ms, const std::vector<double>& upper_ms,
                             double begin_ms, double end_ms, std::vector<double>& ends_ms, std::string& error) {
    ends_ms.clear();
    error.clear();
    const auto n = repaired_starts_ms.size();
    if (!n || n > max_words || predicted_ends_ms.size() != n || lower_ms.size() != n || upper_ms.size() != n ||
        !finite(repaired_starts_ms) || !finite(predicted_ends_ms) || !finite(lower_ms) || !finite(upper_ms) ||
        !std::isfinite(begin_ms) || !std::isfinite(end_ms) || begin_ms >= end_ms) {
        error = "invalid hybrid exact endpoint inputs";
        return false;
    }
    std::vector<double> result(n);
    double previous = begin_ms;
    for (size_t w = 0; w < n; ++w) {
        const double start = repaired_starts_ms[w], predicted = predicted_ends_ms[w];
        if (start < begin_ms - .01 || predicted > end_ms + .01 || predicted <= start ||
            start < previous - .01 || lower_ms[w] > upper_ms[w]) {
            error = "nonphysical hybrid predictions before exact clamp";
            return false;
        }
        previous = predicted;
        result[w] = std::clamp(predicted, lower_ms[w], upper_ms[w]);
        if (start < begin_ms || result[w] > end_ms || result[w] <= start ||
            (w && result[w - 1] > start)) {
            error = "exact hybrid interval bounds violated";
            return false;
        }
    }
    ends_ms = std::move(result);
    return true;
}

} // namespace nemotron_fa
