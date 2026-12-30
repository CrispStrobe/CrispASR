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
    if (!make_start_features(timeline, audio_samples, logp, frames, vocab, blank, hidden, ids, cuts, spans, out, error) ||
        out.words != 2 || out.centers_ms != std::vector<int>({40, 160}) ||
        out.peak_rel_ms != std::vector<int>({40, 0}) ||
        out.context_valid != std::vector<uint8_t>({1, 1, 0, 1, 1, 1, 1, 0}))
        return 7;
    const std::vector<float> expected{2, 2, 0, 5, 5, 5, 2, 0};
    for (size_t i = 0; i < expected.size(); ++i)
        if (out.context[i * local_context_width] != expected[i])
            return 8;
    if (out.audio[0] != 2000.0f || out.audio[81] != 0.0f || out.audio[86] != 0.0f ||
        out.audio[87] != 2087.0f || out.audio[48 * local_channels + 87] != 0.0f || out.audio_valid[0] ||
        !out.audio_valid[24] || out.curves[0] != 0.0f ||
        std::abs(out.curves[24 * 2 + 1] - std::exp(-2.0f)) > 1e-7f)
        return 9;
    if (make_start_features(timeline, audio_samples, logp, frames, vocab, blank, hidden, ids, {{0, 3, 3}}, spans, out,
                            error) || !out.audio.empty() || error.empty())
        return 10;
    return 0;
}
