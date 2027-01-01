#include "nemotron_fa_hybrid_pipeline.h"

#include <algorithm>
#include <cmath>

namespace {
class weights final : public nemotron_fa::local_head_weights {
public:
    std::vector<float> ones = std::vector<float>(256, 1.0f);
    std::vector<float> zeros = std::vector<float>(256, 0.0f);
    mutable int starts = 0, ends = 0, dense_calls = 0;
    bool reject = false, shift = false;
    const float* get(const std::string& n, std::initializer_list<int>) const override {
        if (n == "start.normalizer.std" || n == "start.query_norm.weight" || n == "end.std" || n == "dense.std")
            return ones.data();
        if (n == "start.normalizer.mean" || n == "start.query_norm.bias" || n == "start.activity_bias" ||
            n == "start.offset_bias" || n == "end.mean" || n == "end.bias" || n == "dense.mean")
            return zeros.data();
        return nullptr;
    }
    bool project(const std::string& name, const std::string&, const std::vector<float>& input, int rows, int in,
                 int out, int kernel, std::vector<float>& output) const override {
        if (reject || input.size() != size_t(rows) * in * kernel)
            return false;
        output.assign(size_t(rows) * out, 0.0f);
        if (name == "start.context_projection.weight")
            ++starts;
        if (name == "end.context.0.weight")
            ++ends;
        if (name == "dense.out.weight") {
            ++dense_calls;
            if (shift && rows > 8)
                output[16] = 30.0f;
        }
        return true;
    }
};
bool physical(const nemotron_fa::hybrid_diagnostic_alignment& a, const std::vector<std::string>& units,
              double duration) {
    if (a.alignment.words.size() != units.size())
        return false;
    double prev = 0;
    for (size_t i = 0; i < units.size(); ++i) {
        const auto& w = a.alignment.words[i];
        if (w.text != units[i] || w.start < prev || w.end <= w.start || w.end > duration ||
            !std::isfinite(w.refined_start))
            return false;
        prev = w.end;
    }
    return true;
}
} // namespace

int main() {
    using namespace nemotron_fa;
    const auto mean = hybrid_fusion_method::mean;
    const std::vector<std::string> units{"One", "two", u8"三", "Four", "five"};
    const std::vector<float> audio(6 * 640);
    tokenized_units tokens;
    tokens.blank = acoustic_vocab - 1;
    tokens.ids = {1, 2, 3, 4, 5};
    tokens.cuts = {{0, 1, 0}, {1, 2, 1}, {2, 3, 2}, {3, 4, 3}, {4, 5, 4}};
    tokens.cleaned = units;
    acoustic_output acoustic;
    acoustic.ctc_frames = acoustic.hidden_frames = 6;
    acoustic.log_probs.assign(size_t(6) * acoustic_vocab, -10.0f);
    acoustic.hidden.assign(size_t(6) * acoustic_width, 1.0f);
    for (int t = 0; t < 6; ++t)
        acoustic.log_probs[size_t(t) * acoustic_vocab + (t < 5 ? tokens.ids[t] : tokens.blank)] = 0;
    weights heads, hybrid;
    hybrid_diagnostic_alignment joined, single;
    std::string error;
    if (!hybrid_align_encoded_f32(heads, hybrid, mean, mean, audio, units, tokens, acoustic, 2, joined, error) ||
        !physical(joined, units, .24) || joined.path_changed || heads.starts != 3 || heads.ends != 3 ||
        hybrid.dense_calls != 1)
        return 1;
    heads.starts = heads.ends = hybrid.dense_calls = 0;
    if (!hybrid_align_encoded_f32(heads, hybrid, mean, mean, audio, units, tokens, acoustic, 64, single, error) ||
        !physical(single, units, .24) || single.path_changed || heads.starts != 1 || heads.ends != 1 ||
        hybrid.dense_calls != 1)
        return 2;
    for (size_t w = 0; w < units.size(); ++w) {
        const auto& a = joined.alignment.words[w];
        const auto& b = single.alignment.words[w];
        if (a.start != b.start || a.end != b.end || a.ctc_start != b.ctc_start || a.ctc_end != b.ctc_end ||
            a.refined_start != b.refined_start || a.repaired != b.repaired)
            return 3;
    }
    // A real path change requires START re-pooling but never reruns Dense.
    tokens.ids = {1};
    tokens.cuts = {{0, 1, 0}};
    tokens.cleaned = {"One"};
    std::fill(acoustic.log_probs.begin(), acoustic.log_probs.end(), -10.0f);
    for (int t = 0; t < 6; ++t)
        acoustic.log_probs[size_t(t) * acoustic_vocab + tokens.blank] = 0;
    acoustic.log_probs[1] = .1f;
    acoustic.log_probs[2 * acoustic_vocab + 1] = 0;
    hybrid.shift = true;
    heads.starts = heads.ends = hybrid.dense_calls = 0;
    if (!hybrid_align_encoded_f32(heads, hybrid, mean, mean, audio, {"One"}, tokens, acoustic, 1, joined, error) ||
        !physical(joined, {"One"}, .24) || !joined.path_changed || heads.starts != 2 || heads.ends != 1 ||
        hybrid.dense_calls != 1 || joined.initial_path[0].start != 0 || joined.alignment.token_spans[0].start != 2)
        return 4;
    hybrid.reject = true;
    if (hybrid_align_encoded_f32(heads, hybrid, mean, mean, audio, {"One"}, tokens, acoustic, 1, joined, error) ||
        !joined.alignment.words.empty() || !joined.initial_path.empty() || error.empty())
        return 5;
    hybrid.reject = false;
    tokens.ids[0] = tokens.blank;
    if (hybrid_align_encoded_f32(heads, hybrid, mean, mean, audio, {"One"}, tokens, acoustic, 1, joined, error) ||
        !joined.alignment.words.empty() || error.empty())
        return 6;
    return 0;
}
