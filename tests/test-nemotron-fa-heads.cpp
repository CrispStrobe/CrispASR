#include "nemotron_fa_heads.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {
class fake_weights final : public nemotron_fa::local_head_weights {
public:
    std::vector<float> ones = std::vector<float>(256, 1.0f);
    std::vector<float> zeros = std::vector<float>(256, 0.0f);
    std::vector<float> start_bias = std::vector<float>(33, 2.0f);
    std::vector<float> end_bias = std::vector<float>(61, -3.0f);
    bool reject = false;

    const float* get(const std::string& name, std::initializer_list<int>) const override {
        if (name == "start.offset_bias")
            return start_bias.data();
        if (name == "end.bias")
            return end_bias.data();
        if (name == "start.activity_bias" || name == "start.query_norm.weight" || name == "end.std")
            return ones.data();
        if (name == "start.query_norm.bias" || name == "end.mean")
            return zeros.data();
        return nullptr;
    }
    bool project(const std::string& weight, const std::string&, const std::vector<float>& input, int rows, int in,
                 int out, int kernel, std::vector<float>& output) const override {
        if (reject || input.size() != size_t(rows) * in * kernel)
            return false;
        output.assign(size_t(rows) * out, 0.0f);
        if (weight == "test.conv.weight") {
            if (in != 1 || out != 1 || kernel != 3)
                return false;
            for (int r = 0; r < rows; ++r)
                output[r] = input[3 * r] + 2 * input[3 * r + 1] + 3 * input[3 * r + 2];
        } else if (weight == "test.attn.in_proj_weight") {
            if (in != 256 || out != 768 || kernel != 1)
                return false;
            for (int r = 0; r < rows; ++r)
                std::copy_n(input.data() + size_t(r) * in, in, output.data() + size_t(r) * out + 512);
        } else if (weight == "test.attn.out_proj.weight") {
            if (in != out || kernel != 1)
                return false;
            for (size_t i = 0; i < input.size(); ++i)
                output[i] = input[i] + 1.0f;
        }
        return true;
    }
};

nemotron_fa::start_features start_fixture() {
    nemotron_fa::start_features s;
    s.words = 1;
    s.audio.resize(49 * 91);
    s.context.resize(4 * 1280);
    s.curves.resize(49 * 2);
    s.audio_valid.assign(49, 1);
    s.context_valid = {1, 1, 0, 0};
    s.centers_ms = {120};
    s.peak_rel_ms = {40};
    return s;
}
nemotron_fa::end_features end_fixture() {
    nemotron_fa::end_features e;
    e.words = 1;
    e.audio.resize(77 * 98);
    e.context.resize(4 * 1280);
    e.flux.resize(77);
    e.candidate_valid.assign(61, 0);
    e.centers_ms = {200};
    e.lower_ms = {100};
    e.upper_ms = {300};
    e.base_ms = {180};
    return e;
}
} // namespace

int main() {
    using namespace nemotron_fa;
    fake_weights w;
    std::vector<float> result;
    if (!head_detail::convolution(w, "test.conv", {1, 2, 3, 10, 20, 30}, 2, 3, 1, 1, 3, 1, result) ||
        result != std::vector<float>({8, 14, 8, 80, 140, 80}))
        return 1;
    if (!head_detail::convolution(w, "test.conv", {1, 2, 3, 4, 5}, 1, 5, 1, 1, 3, 2, result) ||
        result != std::vector<float>({11, 16, 22, 10, 13}))
        return 2;
    std::vector<float> query(2 * 256), values(2 * 3 * 256);
    for (int r = 0; r < 6; ++r)
        std::fill_n(values.data() + size_t(r) * 256, 256, float(r + 1));
    if (!head_detail::attention(w, "test.attn", query, values, {1, 0, 1, 0, 0, 0}, 2, 3, result) ||
        result.size() != 512)
        return 3;
    for (int c = 0; c < 256; ++c)
        if (result[c] != 3.0f || result[256 + c] != 0.0f)
            return 4;
    std::string error;
    auto s = start_fixture();
    start_logits logits;
    if (!start_head_forward(w, s, logits, error) || logits.offsets != w.start_bias ||
        logits.activity != std::vector<float>(49, 1.0f))
        return 5;
    std::vector<double> times;
    if (!decode_start_logits(s, logits, times, error) || times.size() != 1 || std::abs(times[0] - 0.120) > 1e-8)
        return 6;
    s.audio_valid.assign(49, 0);
    s.audio_valid[34] = 1;
    // The highest valid physical offset is +100ms; external high logits must not influence it.
    logits.offsets[0] = 100.0f;
    if (!decode_start_logits(s, logits, times, error) || std::abs(times[0] - 0.220) > 1e-8)
        return 7;
    s.audio_valid[34] = 0;
    if (decode_start_logits(s, logits, times, error) || !times.empty() || error.empty())
        return 8;
    s.context_valid[0] = 0;
    if (start_head_forward(w, s, logits, error) || !logits.offsets.empty())
        return 9;
    auto e = end_fixture();
    if (!end_head_forward(w, e, result, error) || result != w.end_bias)
        return 10;
    if (!decode_end_logits(e, result, times, error) || times != std::vector<double>({0.18}))
        return 11;
    e.candidate_valid[2] = 1;  // 100 ms absolute
    e.candidate_valid[22] = 1; // 300 ms absolute
    if (!decode_end_logits(e, result, times, error) || std::abs(times[0] - 0.20) > 1e-8)
        return 12;
    result[2] = 100.0f;
    if (!decode_end_logits(e, result, times, error) || std::abs(times[0] - 0.10) > 1e-8)
        return 13;
    e.upper_ms[0] = 90;
    if (decode_end_logits(e, result, times, error) || !times.empty())
        return 14;
    e = end_fixture();
    w.reject = true;
    if (end_head_forward(w, e, result, error) || !result.empty() || error.empty())
        return 15;
    return 0;
}
