#include "nemotron_fa_features.h"

#include "core/qwen3_ultra_features.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace nemotron_fa {
namespace {

constexpr int margin = 40;
constexpr int hop = 160;
constexpr int frame_length = 400;
constexpr int spectrum_bins = 257;
constexpr float epsilon = 1e-6f;

bool finite(const std::vector<float>& x) {
    return std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); });
}

size_t elements(int rows, int width) {
    return size_t(rows) * width;
}

const std::array<float, frame_length>& hann() {
    static const auto window = [] {
        std::array<float, frame_length> result{};
        const double pi = std::acos(-1.0);
        for (int i = 0; i < frame_length; ++i)
            result[i] = float(0.5 - 0.5 * std::cos(2.0 * pi * i / (frame_length - 1)));
        return result;
    }();
    return window;
}

using spectrum = std::array<float, spectrum_bins>;

void primitives(const std::vector<float>& audio, int tick, float* row, spectrum& magnitude, spectrum& normalized) {
    std::array<double, 512> real{}, imag{};
    const int first = tick * hop - frame_length / 2;
    float energy = 0.0f;
    for (int i = 0; i < frame_length; ++i) {
        const int at = first + i;
        const float x = (at >= 0 && size_t(at) < audio.size()) ? audio[at] * hann()[i] : 0.0f;
        real[i] = x;
        energy += x * x;
    }
    // Same 80-channel triangular filterbank and float64 FFT as Qwen Ultra.
    qwen3_ultra_features::fft512(real, imag);
    const auto& bank = qwen3_ultra_features::mel_bank();
    spectrum power{};
    float mean = 0.0f;
    for (int k = 0; k < spectrum_bins; ++k) {
        magnitude[k] = float(std::hypot(real[k], imag[k]));
        power[k] = magnitude[k] * magnitude[k];
        normalized[k] = std::log(std::max(magnitude[k], epsilon));
        mean += normalized[k];
    }
    mean /= spectrum_bins;
    for (float& v : normalized)
        v -= mean;
    for (int m = 0; m < 80; ++m) {
        float mel = 0.0f;
        for (int k = 0; k < spectrum_bins; ++k)
            mel += bank[m][k] * power[k];
        row[m] = std::log(std::max(mel, epsilon));
    }
    row[80] = std::log(std::max(std::sqrt(energy / frame_length + epsilon), epsilon));
}

// Store IEEE round-to-nearest-even BF16 and binary16 values in F32. All
// operations use powers of two, so ties are representable in binary32.
float bfloat16(float value) {
    uint32_t bits;
    static_assert(sizeof(bits) == sizeof(value), "requires binary32");
    std::memcpy(&bits, &value, sizeof(bits));
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float float16(float value) {
    const float magnitude = std::abs(value);
    if (magnitude >= 65520.0f)
        return std::copysign(std::numeric_limits<float>::infinity(), value);
    if (magnitude == 0.0f)
        return value;
    int exponent = 0;
    std::frexp(magnitude, &exponent);
    const int scale = std::max(-24, exponent - 11);
    const float scaled = std::ldexp(magnitude, -scale);
    float integer = std::floor(scaled);
    const float remainder = scaled - integer;
    if (remainder > 0.5f || (remainder == 0.5f && std::fmod(integer, 2.0f) != 0.0f))
        integer += 1.0f;
    return std::copysign(std::ldexp(integer, scale), value);
}

bool valid_start(const start_features& batch) {
    return batch.words > 0 && batch.words <= 3000 &&
           batch.audio.size() == elements(batch.words * local_start_frames, local_channels) &&
           batch.context.size() == elements(batch.words * 4, local_context_width) &&
           batch.curves.size() == elements(batch.words * local_start_frames, 2) &&
           batch.context_valid.size() == elements(batch.words, 4) &&
           batch.audio_valid.size() == elements(batch.words, local_start_frames) &&
           batch.centers_ms.size() == size_t(batch.words) && batch.peak_rel_ms.size() == size_t(batch.words) &&
           finite(batch.audio) && finite(batch.context) && finite(batch.curves);
}

} // namespace

float round_bfloat16(float value) {
    return bfloat16(value);
}
float round_float16(float value) {
    return float16(value);
}

bool make_local_timeline(const std::vector<float>& audio, local_timeline& output, std::string& error) {
    output = {};
    error.clear();
    if (audio.empty() || audio.size() > 16000u * 120u || !finite(audio)) {
        error = "invalid local-head PCM";
        return false;
    }
    local_timeline result;
    result.origin = -margin;
    result.rows = int((audio.size() + hop - 1) / hop) + 2 * margin + 1;
    result.values.assign(elements(result.rows, local_channels), 0.0f);
    spectrum previous_magnitude{}, previous_normalized{};
    for (int t = 0; t < result.rows; ++t) {
        auto* row = result.values.data() + elements(t, local_channels);
        spectrum magnitude{}, normalized{};
        primitives(audio, t + result.origin, row, magnitude, normalized);
        if (t > 0) {
            auto* previous = row - local_channels;
            row[81] = row[80] - previous[80];
            float positive_flux = 0.0f, previous_sum = 0.0f;
            for (int k = 0; k < spectrum_bins; ++k) {
                positive_flux += std::max(magnitude[k] - previous_magnitude[k], 0.0f);
                previous_sum += previous_magnitude[k];
            }
            row[82] = positive_flux / (previous_sum + epsilon);
            for (int b = 0; b < 4; ++b) {
                const int left = 1 + 64 * b, right = left + 64;
                float distance = 0.0f;
                for (int k = left; k < right; ++k)
                    distance += std::abs(normalized[k] - previous_normalized[k]);
                row[83 + b] = distance / 64.0f;
                previous[87 + b] = row[83 + b];
            }
        }
        previous_magnitude = magnitude;
        previous_normalized = normalized;
    }
    if (!finite(result.values)) {
        error = "nonfinite local-head acoustic timeline";
        return false;
    }
    output = std::move(result);
    return true;
}

bool make_start_features(const local_timeline& timeline, size_t audio_samples, const std::vector<float>& log_probs,
                         int frames, int vocab, int blank, const std::vector<float>& hidden,
                         const std::vector<int>& ids, const std::vector<word_cut>& cuts,
                         const std::vector<ctc_label_span>& token_spans, start_features& output, std::string& error) {
    output = {};
    error.clear();
    if (audio_samples == 0 || audio_samples > 16000u * 120u || timeline.origin != -margin ||
        timeline.rows != int((audio_samples + hop - 1) / hop) + 2 * margin + 1 ||
        timeline.values.size() != elements(timeline.rows, local_channels) || frames <= 0 || frames > 3000 ||
        vocab <= 1 || vocab > 30000 || blank < 0 || blank >= vocab || log_probs.size() != elements(frames, vocab) ||
        hidden.size() < elements(frames, local_context_width) || hidden.size() % local_context_width || ids.empty() ||
        ids.size() != token_spans.size() || ids.size() > size_t(frames) || cuts.empty() || cuts.size() > ids.size() ||
        !finite(timeline.values) || !finite(log_probs) || !finite(hidden)) {
        error = "invalid local-head feature dimensions or input";
        return false;
    }
    int previous_end = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto& span = token_spans[i];
        if (ids[i] < 0 || ids[i] >= vocab || ids[i] == blank || span.start < previous_end || span.end <= span.start ||
            span.end > frames) {
            error = "invalid coarse token path";
            return false;
        }
        previous_end = span.end;
    }
    int next = 0;
    std::vector<float> pools(elements(int(cuts.size()), local_context_width), 0.0f);
    for (size_t i = 0; i < cuts.size(); ++i) {
        const auto& cut = cuts[i];
        if (cut.begin != next || cut.end <= cut.begin || cut.end > int(ids.size()) || cut.first_content < cut.begin ||
            cut.first_content >= cut.end) {
            error = "invalid explicit word cuts";
            return false;
        }
        next = cut.end;
        const int lo = token_spans[cut.begin].start, hi = token_spans[cut.end - 1].end;
        auto* pool = pools.data() + i * local_context_width;
        for (int t = lo; t < hi; ++t)
            for (int c = 0; c < local_context_width; ++c)
                pool[c] += hidden[elements(t, local_context_width) + c];
        for (int c = 0; c < local_context_width; ++c)
            pool[c] /= hi - lo;
    }
    if (next != int(ids.size())) {
        error = "incomplete explicit word cuts";
        return false;
    }

    start_features result;
    result.words = int(cuts.size());
    result.audio.resize(elements(result.words * local_start_frames, local_channels));
    result.context.assign(elements(result.words * 4, local_context_width), 0.0f);
    result.curves.assign(elements(result.words * local_start_frames, 2), 0.0f);
    result.context_valid.assign(elements(result.words, 4), 0);
    result.audio_valid.assign(elements(result.words, local_start_frames), 0);
    for (int w = 0; w < result.words; ++w) {
        const int first = cuts[w].first_content, token = ids[first];
        const int center = token_spans[first].start;
        int peak = center;
        for (int t = center + 1; t < token_spans[first].end; ++t)
            if (log_probs[elements(t, vocab) + token] > log_probs[elements(peak, vocab) + token])
                peak = t;
        result.centers_ms.push_back(center * 40);
        result.peak_rel_ms.push_back((peak - center) * 40);
        auto* context = result.context.data() + elements(w * 4, local_context_width);
        std::copy_n(hidden.data() + elements(center, local_context_width), local_context_width, context);
        result.context_valid[w * 4] = 1;
        const int neighbors[] = {w, w - 1, w + 1};
        for (int slot = 0; slot < 3; ++slot) {
            const int index = neighbors[slot];
            if (index >= 0 && index < result.words) {
                std::copy_n(pools.data() + elements(index, local_context_width), local_context_width,
                            context + elements(slot + 1, local_context_width));
                result.context_valid[w * 4 + slot + 1] = 1;
            }
        }
        for (int f = 0; f < local_start_frames; ++f) {
            const int tick = center * 4 + f - 24;
            const int pos = tick - timeline.origin;
            if (pos < 0 || pos >= timeline.rows) {
                error = "START window exceeds acoustic timeline";
                return false;
            }
            const int row = w * local_start_frames + f;
            auto* dest = result.audio.data() + elements(row, local_channels);
            std::copy_n(timeline.values.data() + elements(pos, local_channels), local_channels, dest);
            if (f == 0)
                std::fill(dest + 81, dest + 87, 0.0f);
            if (f == local_start_frames - 1)
                std::fill(dest + 87, dest + 91, 0.0f);
            if (tick >= 0 && tick <= (frames - 1) * 4) {
                const int frame = std::min(frames - 1, (tick + 2) / 4);
                result.curves[elements(row, 2)] = std::exp(log_probs[elements(frame, vocab) + blank]);
                result.curves[elements(row, 2) + 1] = std::exp(log_probs[elements(frame, vocab) + token]);
            }
            result.audio_valid[row] = tick >= 0 && size_t(tick * hop) < audio_samples;
        }
    }
    if (!finite(result.audio) || !finite(result.context) || !finite(result.curves)) {
        error = "nonfinite START features";
        return false;
    }
    output = std::move(result);
    return true;
}

bool prepare_start_features(const start_features& raw, const std::vector<float>& mean, const std::vector<float>& stddev,
                            start_features& output, std::string& error) {
    output = {};
    error.clear();
    if (!valid_start(raw) || mean.size() != local_channels || stddev.size() != local_channels || !finite(mean) ||
        !finite(stddev) || std::any_of(stddev.begin(), stddev.end(), [](float v) { return v <= 0.0f; })) {
        error = "invalid START normalizer or batch";
        return false;
    }
    start_features result = raw;
    for (size_t i = 0; i < result.audio.size(); ++i) {
        const size_t c = i % local_channels;
        const float normalized = (bfloat16(result.audio[i]) - mean[c]) / stddev[c];
        if (!std::isfinite(normalized)) {
            error = "nonfinite START normalized feature";
            return false;
        }
        result.audio[i] = bfloat16(normalized);
    }
    for (float& x : result.context)
        x = float16(x);
    for (float& x : result.curves)
        x = float16(x);
    if (!valid_start(result)) {
        error = "overflow in START preparation";
        return false;
    }
    output = std::move(result);
    return true;
}

bool repair_local_intervals(const std::vector<local_interval>& raw, double duration,
                            std::vector<local_interval>& output, std::string& error) {
    output = {};
    error.clear();
    if (!std::isfinite(duration) || duration <= 0.0 || raw.size() > 3000) {
        error = "invalid local repair duration or word count";
        return false;
    }
    if (raw.empty())
        return true;
    std::vector<local_interval> result = raw;
    for (const auto& interval : result) {
        if (!std::isfinite(interval.start) || !std::isfinite(interval.end)) {
            error = "nonfinite word boundary";
            return false;
        }
    }
    const double minimum = std::min(0.010, duration / result.size());
    for (size_t i = 0; i + 1 < result.size(); ++i) {
        auto& current = result[i];
        auto& following = result[i + 1];
        if (current.end <= following.start)
            continue;
        const double cut = std::max(following.start, current.start + minimum);
        if (cut > following.start) {
            following.start = cut;
            following.end = std::max(following.end, cut + minimum);
        }
        current.end = cut;
    }
    double cursor = 0.0;
    for (size_t i = 0; i < result.size(); ++i) {
        const double latest_end = duration - minimum * (result.size() - i - 1);
        const double latest_start = std::max(cursor, latest_end - minimum);
        const double start = std::min(std::max(result[i].start, cursor), latest_start);
        const double end =
            std::min(duration, std::min(std::max(result[i].end, start + minimum), std::max(start, latest_end)));
        if (!(0.0 <= start && start < end && end <= duration)) {
            error = "word intervals cannot fit in audio duration";
            return false;
        }
        result[i] = {start, end};
        cursor = end;
    }
    output = std::move(result);
    return true;
}

bool make_end_features(const local_timeline& timeline, size_t audio_samples, const std::vector<float>& log_probs,
                       int frames, int vocab, int blank, const std::vector<float>& hidden, const std::vector<int>& ids,
                       const std::vector<word_cut>& cuts, const std::vector<ctc_label_span>& token_spans,
                       const start_features& shared_start, const std::vector<local_interval>& repaired,
                       end_features& output, std::string& error) {
    output = {};
    error.clear();
    if (audio_samples == 0 || audio_samples > 16000u * 120u || timeline.origin != -margin ||
        timeline.rows != int((audio_samples + hop - 1) / hop) + 2 * margin + 1 ||
        timeline.values.size() != elements(timeline.rows, local_channels) || frames <= 0 || frames > 3000 ||
        vocab <= 1 || vocab > 30000 || blank < 0 || blank >= vocab || log_probs.size() != elements(frames, vocab) ||
        hidden.size() < elements(frames, local_context_width) || hidden.size() % local_context_width || ids.empty() ||
        ids.size() != token_spans.size() || ids.size() > size_t(frames) || cuts.empty() || cuts.size() > ids.size() ||
        repaired.size() != cuts.size() || !valid_start(shared_start) || size_t(shared_start.words) != cuts.size() ||
        !finite(timeline.values) || !finite(log_probs) || !finite(hidden)) {
        error = "invalid END feature dimensions or input";
        return false;
    }
    int previous_end = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto& span = token_spans[i];
        if (ids[i] < 0 || ids[i] >= vocab || ids[i] == blank || span.start < previous_end || span.end <= span.start ||
            span.end > frames) {
            error = "invalid END coarse token path";
            return false;
        }
        previous_end = span.end;
    }
    int next = 0;
    const double duration = double(audio_samples) / 16000.0;
    double previous_time = 0.0;
    for (size_t i = 0; i < cuts.size(); ++i) {
        const auto& cut = cuts[i];
        const auto& interval = repaired[i];
        if (cut.begin != next || cut.end <= cut.begin || cut.end > int(ids.size()) || cut.first_content < cut.begin ||
            cut.first_content >= cut.end || shared_start.centers_ms[i] != token_spans[cut.first_content].start * 40 ||
            !std::isfinite(interval.start) || !std::isfinite(interval.end) || interval.start < previous_time ||
            interval.end <= interval.start || interval.end > duration) {
            error = "invalid END cuts or repaired START intervals";
            return false;
        }
        previous_time = interval.end;
        next = cut.end;
    }
    if (next != int(ids.size())) {
        error = "incomplete END word cuts";
        return false;
    }

    end_features result;
    result.words = int(cuts.size());
    result.audio.resize(elements(result.words * local_end_frames, local_end_channels));
    result.context.resize(elements(result.words * 4, local_context_width));
    result.flux.resize(elements(result.words, local_end_frames));
    result.candidate_valid.resize(elements(result.words, local_end_offsets));
    const double duration_ms = double(audio_samples) / 16.0;
    const double minimum_ms = std::min(10.0, duration_ms / result.words);
    for (int w = 0; w < result.words; ++w) {
        const int last = cuts[w].end - 1, last_token = ids[last];
        const int next_token = w + 1 < result.words ? ids[cuts[w + 1].first_content] : blank;
        const int center = token_spans[last].end * 40;
        const double start = repaired[w].start * 1000.0, base = repaired[w].end * 1000.0;
        const double lower = std::min(start + minimum_ms, base);
        const double upper = w + 1 < result.words ? repaired[w + 1].start * 1000.0 : duration_ms;
        result.centers_ms.push_back(center);
        result.lower_ms.push_back(lower);
        result.upper_ms.push_back(upper);
        result.base_ms.push_back(base);
        auto* ctx = result.context.data() + elements(w * 4, local_context_width);
        const int anchor = std::min(frames - 1, (center + 20) / 40);
        std::copy_n(hidden.data() + elements(anchor, local_context_width), local_context_width, ctx);
        std::copy_n(shared_start.context.data() + elements(w * 4 + 1, local_context_width), 3 * local_context_width,
                    ctx + local_context_width);
        for (int c = 0; c < 4 * local_context_width; ++c)
            ctx[c] = float16(ctx[c]);

        for (int f = 0; f < local_end_frames; ++f) {
            const int tick = center / 10 + f - 20;
            const int pos = tick - timeline.origin;
            const int row = w * local_end_frames + f;
            auto* dest = result.audio.data() + elements(row, local_end_channels);
            std::copy_n(timeline.values.data() + elements(std::clamp(pos, 0, timeline.rows - 1), local_channels),
                        local_channels, dest);
            if (f == 0)
                std::fill(dest + 81, dest + 87, 0.0f);
            if (f == local_end_frames - 1)
                std::fill(dest + 87, dest + 91, 0.0f);
            result.flux[row] = dest[82];
            dest[82] = 0.0f;
            if (tick >= 0 && tick <= (frames - 1) * 4) {
                const int frame = std::min(frames - 1, (tick + 2) / 4);
                dest[91] = std::exp(log_probs[elements(frame, vocab) + blank]);
                dest[92] = std::exp(log_probs[elements(frame, vocab) + last_token]);
                dest[93] = std::exp(log_probs[elements(frame, vocab) + next_token]);
            }
            const float time = float(tick * 10);
            dest[94] = std::clamp(time - float(start), -1000.0f, 1000.0f) / 500.0f;
            dest[95] = std::clamp(float(upper) - time, -1000.0f, 1000.0f) / 500.0f;
            dest[96] = (time - float(center)) / 500.0f;
            dest[97] = tick >= 0 && size_t(tick * hop) < audio_samples && pos >= 0 && pos < timeline.rows;
            for (int c = 0; c < local_end_channels; ++c) {
                if (!std::isfinite(dest[c])) {
                    error = "nonfinite END feature";
                    return false;
                }
                dest[c] = float16(dest[c]);
            }
        }
        for (int i = 0; i < local_end_offsets; ++i) {
            const double time = center - 120 + i * 10;
            result.candidate_valid[w * local_end_offsets + i] = time >= lower - 1e-6 && time <= upper + 1e-6;
        }
    }
    if (!finite(result.audio) || !finite(result.context) || !finite(result.flux)) {
        error = "overflow in END features";
        return false;
    }
    output = std::move(result);
    return true;
}

} // namespace nemotron_fa
