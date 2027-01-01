#include "nemotron_fa_features.h"

#include <cmath>
#include <limits>

int main() {
    using namespace nemotron_fa;
    std::string error;
    local_timeline timeline;
    if (!make_local_timeline(std::vector<float>(160, 0.0f), timeline, error) || timeline.origin != -40 ||
        timeline.rows != 82 || timeline.values.size() != 82u * local_channels)
        return 1;
    for (int t = 0; t < timeline.rows; ++t) {
        const auto* row = timeline.values.data() + size_t(t) * local_channels;
        for (int c = 0; c < 80; ++c)
            if (std::abs(row[c] - std::log(1e-6f)) > 1e-6f)
                return 2;
        if (std::abs(row[80] - std::log(0.001f)) > 1e-6f)
            return 3;
        for (int c = 81; c < local_channels; ++c)
            if (row[c] != 0.0f)
                return 4;
    }
    if (make_local_timeline({std::numeric_limits<float>::quiet_NaN()}, timeline, error) || !timeline.values.empty() ||
        error.empty())
        return 5;
    constexpr int audio_samples = 3200, frames = 5, vocab = 6, blank = 5;
    if (!make_local_timeline(std::vector<float>(audio_samples, 0.0f), timeline, error))
        return 6;
    for (int t = 0; t < timeline.rows; ++t)
        for (int c = 0; c < local_channels; ++c)
            timeline.values[size_t(t) * local_channels + c] = float(t * 100 + c);
    std::vector<float> hidden(size_t(frames) * local_context_width), logp(size_t(frames) * vocab, -2.0f);
    for (int t = 0; t < frames; ++t)
        for (int c = 0; c < local_context_width; ++c)
            hidden[size_t(t) * local_context_width + c] = float(t + 1);
    logp[2 * vocab + 2] = -1.0f;
    const std::vector<int> ids{1, 2, 3};
    const std::vector<word_cut> cuts{{0, 2, 1}, {2, 3, 2}};
    const std::vector<ctc_label_span> spans{{0, 1}, {1, 3}, {4, 5}};
    start_features out;
    if (!make_start_features(timeline, audio_samples, logp, frames, vocab, blank, hidden, ids, cuts, spans, out,
                             error) ||
        out.words != 2 || out.centers_ms != std::vector<int>({40, 160}) ||
        out.peak_rel_ms != std::vector<int>({40, 0}) ||
        out.context_valid != std::vector<uint8_t>({1, 1, 0, 1, 1, 1, 1, 0}))
        return 7;
    const std::vector<float> expected{2, 2, 0, 5, 5, 5, 2, 0};
    for (size_t i = 0; i < expected.size(); ++i)
        if (out.context[i * local_context_width] != expected[i])
            return 8;
    if (out.audio[0] != 2000.0f || out.audio[81] != 0.0f || out.audio[86] != 0.0f || out.audio[87] != 2087.0f ||
        out.audio[48 * local_channels + 87] != 0.0f || out.audio_valid[0] || !out.audio_valid[24] ||
        out.curves[0] != 0.0f || std::abs(out.curves[24 * 2 + 1] - std::exp(-2.0f)) > 1e-7f)
        return 9;
    start_features prepared, rounding = out;
    rounding.audio[0] = 1.00390625f;
    rounding.audio[1] = 1.01171875f;
    rounding.context[0] = 1.00048828125f;
    rounding.context[1] = 1.00146484375f;
    rounding.curves[0] = std::ldexp(1.0f, -25);
    rounding.curves[1] = std::ldexp(3.0f, -25);
    std::vector<float> mean(local_channels, 0.0f), stddev(local_channels, 1.0f);
    if (!prepare_start_features(rounding, mean, stddev, prepared, error) || prepared.audio[0] != 1.0f ||
        prepared.audio[1] != 1.015625f || prepared.context[0] != 1.0f || prepared.context[1] != 1.001953125f ||
        prepared.curves[0] != 0.0f || prepared.curves[1] != std::ldexp(1.0f, -23) ||
        prepared.centers_ms != out.centers_ms || prepared.context_valid != out.context_valid)
        return 11;
    stddev[0] = 0.0f;
    if (prepare_start_features(rounding, mean, stddev, prepared, error) || !prepared.audio.empty())
        return 12;
    std::vector<local_interval> repaired;
    if (!repair_local_intervals({{0.04, 0.19}, {0.16, 0.25}}, 0.2, repaired, error) || repaired.size() != 2 ||
        repaired[0].start != 0.04 || repaired[0].end != 0.16 || repaired[1].start != 0.16 || repaired[1].end != 0.2)
        return 13;
    if (!repair_local_intervals({{-1.0, 1.0}, {-2.0, -1.0}}, 0.012, repaired, error) || repaired[0].start != 0.0 ||
        repaired[0].end != repaired[1].start || repaired[1].end != 0.012 || repaired[0].end <= repaired[0].start)
        return 14;
    if (repair_local_intervals({{0.0, std::numeric_limits<double>::quiet_NaN()}}, 1.0, repaired, error) ||
        !repaired.empty() || error.empty())
        return 15;
    if (!repair_local_intervals({{0.04, 0.12}, {0.16, 0.2}}, 0.2, repaired, error))
        return 16;
    timeline.values[52u * local_channels + 82] = 10000000.0f;
    end_features end;
    if (!make_end_features(timeline, audio_samples, logp, frames, vocab, blank, hidden, ids, cuts, spans, out, repaired,
                           end, error) ||
        end.centers_ms != std::vector<int>({120, 200}) || end.lower_ms != std::vector<double>({50, 170}) ||
        end.upper_ms != std::vector<double>({160, 200}) || end.flux[20] != 10000000.0f ||
        end.audio[20 * local_end_channels + 82] != 0.0f || end.context[0] != 4.0f ||
        end.context[local_context_width] != 2.0f || end.audio[0 * local_end_channels + 97] != 0.0f ||
        end.audio[20 * local_end_channels + 97] != 1.0f)
        return 17;
    for (int i = 0; i < local_end_offsets; ++i) {
        if (end.candidate_valid[i] != (i >= 5 && i <= 16) ||
            end.candidate_valid[local_end_offsets + i] != (i >= 9 && i <= 12))
            return 18;
    }
    if (make_end_features(timeline, audio_samples, logp, frames, vocab, blank, hidden, ids, cuts, spans, out,
                          {{0.04, 0.19}, {0.16, 0.2}}, end, error) ||
        !end.audio.empty() || error.empty())
        return 19;
    if (make_start_features(timeline, audio_samples, logp, frames, vocab, blank, hidden, ids, {{0, 3, 3}}, spans, out,
                            error) ||
        !out.audio.empty() || error.empty())
        return 10;
    return 0;
}
