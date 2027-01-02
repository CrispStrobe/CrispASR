#pragma once
#include "tensor.h"
#include "vocoder.h"

namespace voice {
inline constexpr size_t max_ids = 512; // Includes BOS and EOS.

struct Result {
    std::vector<int32_t> duration;
    Values mel, controls, samples;
};

inline Sequence encode(const Model &m, const string &projection, const string &blocks,
                       const Sequence &input, size_t width, size_t kernel) {
    auto x = convolution(m, projection, input, width);
    for (int i = 0; i < 3; ++i) {
        string base = blocks + std::to_string(i);
        auto h = convolution(m, base + "_C0", x, width, kernel);
        silu(h);
        auto residual = convolution(m, base + "_C1", h, width, kernel);
        float scale = m(base + "_SCALE", {1})[0];
        add_scaled(x.data.data(), residual.data.data(), scale, x.data.size());
    }
    return x;
}

inline std::vector<int32_t> durations(const Model &m, const std::vector<int> &ids) {
    require(!ids.empty() && ids.size() <= max_ids, "Expected 1 to 512 tokens");
    const auto &table = m("DUR_EMB", {123, 26});
    Sequence input(ids.size(), 29);
    for (size_t t = 0; t < ids.size(); ++t) {
        require(ids[t] >= 0 && ids[t] < 123, "Token outside vocabulary");
        std::copy_n(table.data() + 26 * ids[t], 26, input[t]);
        input[t][28] = 1;
    }
    auto hidden = encode(m, "DUR_PROJ", "DUR_B", input, 26, 3);
    auto logits = convolution(m, "DUR_OUT", hidden, 1);
    std::vector<int32_t> result;
    for (float v : logits.data) {
        require(std::isfinite(v), "Invalid duration logit");
        result.push_back(static_cast<int32_t>(std::nearbyint(std::clamp(std::exp(v), 1.0f, 80.0f))));
    }
    return result;
}

inline Sequence acoustic(const Model &m, const std::vector<int> &ids,
                         const std::vector<int32_t> &duration) {
    const auto &table = m("AC_EMB", {123, 48});
    Sequence input(ids.size(), 50);
    size_t frames = 0;
    for (size_t t = 0; t < ids.size(); ++t) {
        std::copy_n(table.data() + 48 * ids[t], 48, input[t]);
        input[t][49] = std::log1p(float(duration[t])) / std::log(81.0f);
        frames += duration[t];
    }
    auto tokens = encode(m, "AC_TPROJ", "AC_TB", input, 48, 5);
    Sequence expanded(frames, 51);
    size_t frame = 0;
    for (size_t t = 0; t < ids.size(); ++t) {
        int d = duration[t];
        for (int j = 0; j < d; ++j) {
            std::copy_n(tokens[t], 48, expanded[frame]);
            expanded[frame][50] = d > 1 ? float(j) / (d - 1) : 0;
            ++frame;
        }
    }
    auto hidden = encode(m, "AC_FPROJ", "AC_FB", expanded, 48, 5);
    return convolution(m, "AC_OUT", hidden, 100);
}

inline Result synthesize(const string &path, const std::vector<int> &ids) {
    Model model(path);
    Result result;
    result.duration = durations(model, ids);
    auto mel = acoustic(model, ids, result.duration);
    auto controls = predict_controls(model, mel);
    result.samples = render(model, controls);
    result.mel.swap(mel.data);
    for (const auto &row : controls) result.controls.insert(result.controls.end(), row.begin(), row.end());
    return result;
}
} // namespace voice
