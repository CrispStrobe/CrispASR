#include "nemotron_fa_hybrid.h"

#include <algorithm>
#include <cmath>
#include <limits>

int main() {
    using namespace nemotron_fa;
    std::string error;
    hybrid_dense_scores dense;
    dense.ticks = 3;
    dense.words = 1;
    dense.global = {0, 10, 2, 20, 4, 30};
    dense.conditioned = {0, 1, 2, -1, -2, -3};
    std::vector<double> output;
    if (!hybrid_dense_at(dense, 0, 5, {-5, 0, 5, 15, 25}, output, error) ||
        output != std::vector<double>({0, 0, 1.5, 4.5, 6}))
        return 1;
    if (!hybrid_dense_at(dense, 1, 3, {0, 15, 30}, output, error) ||
        output != std::vector<double>({9, 22.5, 27}))
        return 2;
    std::vector<float> logits(33, 0.0f);
    std::vector<uint8_t> valid(33, 0);
    valid[16] = 1;
    if (!hybrid_boundary_scores(dense, 2, {0}, logits, valid, output, error) ||
        output.size() != 3 || std::abs(output[0] - .5 * (3 + std::log(5.0))) > 1e-6 ||
        output[1] != 3 || output[2] != 3)
        return 3;
    valid[16] = 0;
    if (hybrid_boundary_scores(dense, 2, {0}, logits, valid, output, error) || !output.empty())
        return 4;
    // Explicit leading spacing token; repeated ID requires an internal blank.
    // Flat emissions and zero boundary bonuses exercise exact tie order.
    std::vector<ctc_label_span> spans;
    std::vector<float> flat(6 * 4, 0.0f);
    std::vector<double> scores(2 * 7, 0.0);
    if (!hybrid_ctc_path(flat, 6, 4, 3, {0, 1, 1}, {{0, 2, 1}, {2, 3, 2}}, scores, spans, error) ||
        spans.size() != 3)
        return 5;
    // On a terminal tie prefer trailing blank. Stay > step > skip on all
    // other ties makes the earliest feasible path and trailing blank run.
    if (spans[0].start != 0 || spans[0].end != 1 || spans[1].start != 1 || spans[1].end != 2 ||
        spans[2].start != 3 || spans[2].end != 4)
        return 6;
    scores[4] = 10.0;
    if (!hybrid_ctc_path(flat, 6, 4, 3, {0, 1, 1}, {{0, 2, 1}, {2, 3, 2}}, scores, spans, error))
        return 7;
    // Entry at frame 4 leaves no room for repeated ID and intervening
    // blank, so the infeasible bonus cannot corrupt the traceback.
    if (spans[1].start == 4 || spans[2].start <= spans[1].end)
        return 8;
    if (hybrid_ctc_path(flat, 6, 4, 3, {0, 1, 1}, {{0, 2, 2}, {2, 3, 2}}, scores, spans, error) ||
        !spans.empty())
        return 9;

    // Two START rows: symmetric supported candidates and all-invalid
    // fallback. Posterior slots must always be exactly zero.
    const int count = 33;
    logits.assign(2 * count, 0.0f);
    std::vector<double> extra(2 * count, 0.0), times;
    valid.assign(2 * count, 0);
    for (int w = 0; w < 2; ++w)
        for (int i = 0; i < count; ++i)
            times.push_back(100.0 + 100.0 * w - 160.0 + 10.0 * i);
    valid[15] = valid[17] = 1;
    hybrid_fusion_batch batch;
    if (!hybrid_fusion_features(0, 2, logits, extra, valid, times, {100, 200}, {140, 240}, {0, 0}, {300, 300},
                                {100, 200}, batch, error) || batch.bad != std::vector<uint8_t>({0, 1}) ||
        !batch.valid[count] || batch.local[0] != -24 || batch.local[15] != 0 ||
        batch.features[0] != 0 || std::abs(batch.features[1] - .1f) > 1e-7f || batch.features[3] != .5f ||
        std::abs(batch.features[14] - 2.0f / 33.0f) > 1e-7f)
        return 10;
    for (int w = 0; w < 2; ++w)
        for (int i = 8; i < 12; ++i)
            if (batch.features[w * 15 + i] != 0)
                return 11;
    std::vector<float> params(8, 0.0f), predicted, probs;
    if (!hybrid_fusion_apply(batch, params, hybrid_fusion_method::mean, predicted, probs, error) ||
        predicted != std::vector<float>({100, 200}) || probs[15] != .5f || probs[17] != .5f || probs[0] != 0)
        return 12;
    if (!hybrid_fusion_apply(batch, params, hybrid_fusion_method::median, predicted, probs, error) ||
        predicted != std::vector<float>({90, 200}))
        return 13;
    params[7] = 100.0f;
    if (!hybrid_fusion_apply(batch, params, hybrid_fusion_method::mean, predicted, probs, error) ||
        predicted[1] != 220.0f)
        return 14;
    if (!hybrid_exact_end_bounds({100.0, 200.0}, {200.005f, 300.005f}, {110.0, 210.0}, {200.0, 300.0},
                                 0.0, 300.0, output, error) ||
        output != std::vector<double>({200.0, 300.0}))
        return 15;
    if (hybrid_exact_end_bounds({100.0, 200.0}, {200.1f, 300.0f}, {110.0, 210.0}, {200.0, 300.0},
                                0.0, 300.0, output, error) || !output.empty())
        return 16;
    return 0;
}
