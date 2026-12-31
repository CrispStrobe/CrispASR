#include "nemotron_fa_dense.h"

#include <algorithm>
#include <cmath>

namespace {
class weights final : public nemotron_fa::local_head_weights {
public:
    bool reject = false;
    const float* get(const std::string&, std::initializer_list<int>) const override { return nullptr; }
    bool project(const std::string& w, const std::string&, const std::vector<float>& input, int rows, int in, int out,
                 int kernel, std::vector<float>& result) const override {
        if (reject || input.size() != size_t(rows) * in * kernel)
            return false;
        result.assign(size_t(rows) * out, 0.0f);
        if (w == "dense.out.weight") {
            for (int r = 0; r < rows; ++r) {
                result[2 * r] = 2;
                result[2 * r + 1] = 3;
            }
        } else if (w == "dense.k.weight") {
            std::fill(result.begin(), result.end(), 1.0f);
        } else if (w == "dense.q.weight") {
            std::fill(result.begin(), result.end(), 2.0f);
        } else if (w == "fusion.start.net.0.weight") {
            for (int r = 0; r < rows; ++r)
                if (input[r * 15 + 8] != 0.0f || input[r * 15 + 11] != 0.0f)
                    return false;
        }
        return true;
    }
};
} // namespace

int main() {
    using namespace nemotron_fa;
    std::string error;
    local_timeline timeline;
    const std::vector<float> audio(1440);
    if (!make_local_timeline(audio, timeline, error))
        return 1;
    timeline.values[40 * local_channels] = 1.00048828125f;
    timeline.values[40 * local_channels + 1] = 20.0f;
    std::vector<float> hidden(2 * local_context_width, 1.0f), mean(80), stddev(80, 1.0f);
    std::fill_n(hidden.data() + local_context_width, local_context_width, 3.0f);
    const std::vector<word_cut> cuts{{0, 2, 1}};
    const std::vector<ctc_label_span> spans{{0, 1}, {1, 2}};
    hybrid_dense_input prepared;
    if (!make_hybrid_dense_input(timeline, audio.size(), hidden, 2, cuts, spans, mean, stddev, prepared, error) ||
        prepared.ticks != 9 || prepared.padded_ticks != 12 || prepared.words != 1 ||
        prepared.valid != std::vector<uint8_t>({1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0}) || prepared.mel[0] != 1.0f ||
        prepared.mel[1] != 12.0f || prepared.mel.back() != 0.0f ||
        prepared.context != std::vector<float>(local_context_width, 2.0f) || prepared.hidden.back() != 3.0f ||
        prepared.hidden[0] != 1.0f)
        return 2;
    std::vector<float> norm{1, 3, 10, 14, 3, 5, 14, 18, 123, 123, 123, 123};
    if (!dense_detail::masked_group_norm(norm, {1, 1, 0}, 4, 2) || std::abs(norm[0] + std::sqrt(2.0f)) > 1e-4f ||
        std::abs(norm[3]) > 1e-6f || norm[8] != 0.0f)
        return 3;
    weights w;
    hybrid_dense_scores dense;
    if (!hybrid_dense_forward_f32(w, prepared, dense, error) || dense.ticks != 9 || dense.words != 1 ||
        dense.global.size() != 18 || dense.conditioned.size() != 18)
        return 4;
    for (int i = 0; i < dense.ticks; ++i)
        if (dense.global[2 * i] != 2 || dense.global[2 * i + 1] != 3 ||
            std::abs(dense.conditioned[i] - 64.0f / std::sqrt(32.0f)) > 1e-5f ||
            dense.conditioned[i] != dense.conditioned[i + dense.ticks])
            return 5;
    std::vector<double> times(33), extra(33);
    for (int i = 0; i < 33; ++i)
        times[i] = i * 10 - 160;
    std::vector<uint8_t> mask(33, 0);
    mask[16] = 1;
    hybrid_fusion_batch batch;
    if (!hybrid_fusion_features(0, 1, std::vector<float>(33), extra, mask, times, {0}, {40}, {0}, {90}, {0}, batch,
                                error))
        return 6;
    batch.features[8] = 5;
    batch.features[11] = 7;
    std::vector<float> adapt, end, prob;
    if (!hybrid_fusion_forward(w, batch, hybrid_fusion_method::mean, adapt, end, prob, error) ||
        adapt != std::vector<float>(4) || end != std::vector<float>({0}) || prob[16] != 1.0f)
        return 7;
    w.reject = true;
    if (hybrid_dense_forward_f32(w, prepared, dense, error) || !dense.global.empty() || error.empty() ||
        hybrid_fusion_forward(w, batch, hybrid_fusion_method::mean, adapt, end, prob, error) || !adapt.empty() ||
        !end.empty() || !prob.empty())
        return 8;
    stddev[0] = 0;
    if (make_hybrid_dense_input(timeline, audio.size(), hidden, 2, cuts, spans, mean, stddev, prepared, error) ||
        !prepared.mel.empty())
        return 9;
    return 0;
}
