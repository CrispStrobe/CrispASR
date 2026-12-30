#include "nemotron_fa_acoustic.h"

#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace nemotron_fa;

namespace {

struct fake_weights : acoustic_weights {
    struct entry {
        std::vector<int> shape;
        std::vector<float> data;
    };
    std::map<std::string, entry> tensors;
    const float* get(const std::string& name, std::initializer_list<int> shape) const override {
        auto i = tensors.find(name);
        return i != tensors.end() && i->second.shape == std::vector<int>(shape) ? i->second.data.data() : nullptr;
    }
    void add(const std::string& name, std::initializer_list<int> shape, int seed, bool norm = false) {
        size_t n = 1;
        for (int d : shape)
            n *= d;
        auto& e = tensors[name];
        e.shape = shape;
        e.data.resize(n);
        for (size_t j = 0; j < n; ++j) {
            const float v = float(int((j * 7 + seed * 3) % 23) - 11) / 32;
            e.data[j] = norm ? 1 + v / 4 : v;
        }
    }
    void norm(const std::string& name, int width, int seed) {
        add(name + ".weight", {width}, seed, true);
        add(name + ".bias", {width}, seed + 1);
    }
    void matrix(const std::string& name, int in, int out, int seed, bool bias = true) {
        add(name + ".weight", {out, in}, seed);
        if (bias)
            add(name + ".bias", {out}, seed + 1);
    }
};

// Fixed-width synthetic provider exercises actual acoustic_forward orchestration
// without the multi-gigabyte checkpoint. Matrix math is covered independently
// by the tiny transformer fixture; this provider deliberately gives zero
// projections, norms with unit scales, and a zero convolution.
struct zero_acoustic : acoustic_weights {
    std::vector<float> zeros = std::vector<float>(acoustic_width, 0.0f);
    std::vector<float> ones = std::vector<float>(acoustic_width, 1.0f);
    std::vector<float> bank = std::vector<float>(128 * 257, 0.0f);
    std::vector<float> conv = std::vector<float>(size_t(acoustic_width) * acoustic_width * 2, 0.0f);
    float scale = 0.1f;
    bool broken = false;

    const float* get(const std::string& name, std::initializer_list<int> shape) const override {
        const std::vector<int> dims(shape);
        if (name == "frontend.window" && dims == std::vector<int>{400})
            return zeros.data();
        if (name == "frontend.fb" && dims == std::vector<int>{1, 128, 257})
            return bank.data();
        if (name == "adapter.upsample.weight" && dims == std::vector<int>{acoustic_width, acoustic_width, 2})
            return conv.data();
        if (name == "adapter.upsample.bias" && dims == std::vector<int>{acoustic_width})
            return zeros.data();
        if (name == "adapter.residual_scale" && dims == std::vector<int>{1})
            return broken ? nullptr : &scale;
        if (dims == std::vector<int>{acoustic_width} || dims == std::vector<int>{128} || dims == std::vector<int>{80}) {
            if (name.find(".weight") != std::string::npos)
                return ones.data();
            if (name.find(".bias") != std::string::npos)
                return zeros.data();
        }
        return nullptr;
    }
    bool linear(const std::string& name, const std::vector<float>& input, int rows, int in, int out, bool bias,
                bool pointwise, std::vector<float>& output) const override {
        if (input.size() != size_t(rows) * in || pointwise != (name == "adapter.ctc") ||
            (pointwise && (in != acoustic_width || out != acoustic_vocab || !bias)))
            return false;
        output.assign(size_t(rows) * out, 0.0f);
        return true;
    }
};

bool near(const std::vector<float>& a, const std::vector<float>& b, float tolerance = 2e-5f) {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a[i]) || std::abs(a[i] - b[i]) > tolerance)
            return false;
    return true;
}

} // namespace

int main() {
    fake_weights w;
    w.add("input", {3, 8}, 3);
    w.norm("test.embed_norm", 8, 10);
    const std::string l = "test.layers.0";
    w.norm(l + ".norm1", 8, 12);
    w.matrix(l + ".attn.w_qkv", 8, 24, 14, false);
    w.norm(l + ".attn.q_norm", 4, 15);
    w.norm(l + ".attn.k_norm", 4, 17);
    w.matrix(l + ".attn.out_proj", 8, 8, 19);
    w.norm(l + ".norm2", 8, 21);
    w.matrix(l + ".ffn.net.0", 8, 12, 23);
    w.matrix(l + ".ffn.net.3", 12, 8, 25);
    w.norm("test.final_norm", 8, 27);
    // Independent NumPy reference: nonidentity affine layer/head norms,
    // two attention heads, partial split-half RoPE, true GELU and both residuals.
    const std::vector<float> expected = {0.084841162f,  0.810584374f,  -1.650484374f, -0.144047231f, 0.813177192f,
                                         1.506346473f,  -1.162184909f, 0.438585984f,  1.282472948f,  -0.604911575f,
                                         -1.211699110f, 0.515308373f,  -1.392191008f, -0.029762873f, 0.591526271f,
                                         1.457880594f,  -0.656288841f, 1.125209708f,  0.465357921f,  -0.642319788f,
                                         1.136935154f,  0.824351352f,  -1.940781364f, 0.348224882f};
    const auto input = w.tensors["input"].data;
    std::string error;
    auto x = input;
    int seen = 0;
    acoustic_observer observe = [&](const std::string& name, int index, int rows, int width,
                                    const std::vector<float>& a) {
        if (index == 4 && rows == 3 && width == 8 && a.size() == 24 && (name == l || name == "test.final"))
            ++seen;
    };
    if (!acoustic_detail::transformer(w, "test", {8, 2, 12, 1}, x, 3, 4, observe, 1, error) || !near(x, expected) ||
        seen != 2)
        return 1;
    auto parallel = input;
    if (!acoustic_detail::transformer(w, "test", {8, 2, 12, 1}, parallel, 3, 4, {}, 3, error) || x != parallel)
        return 2;
    if (acoustic_detail::transformer(w, "test", {8, 3, 12, 1}, x, 3, 0, {}, 1, error) || error.empty())
        return 3;
    w.tensors.erase(l + ".attn.k_norm.weight");
    if (acoustic_detail::transformer(w, "test", {8, 2, 12, 1}, x, 3, 0, {}, 1, error) || error.empty())
        return 4;

    // Input-major [in,out,phase] orientation; unequal phase/output values
    // catch both transposed channels and phase-order mistakes.
    w.tensors["adapter.upsample.weight"] = {{2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}};
    w.tensors["adapter.upsample.bias"] = {{2}, {0.5f, -0.5f}};
    if (!acoustic_detail::upsample(w, {2, -1, 0, 3}, 2, 2, x, 2) ||
        !near(x, {-2.5f, -1.5f, -1.5f, -0.5f, 15.5f, 20.5f, 18.5f, 23.5f}))
        return 5;
    x = {1000, 1001, 1002, -1000, -1000, -1000};
    if (!acoustic_detail::log_softmax(x, 2, 3) ||
        !near(x, {-2.407606f, -1.407606f, -0.407606f, -1.098612f, -1.098612f, -1.098612f}))
        return 6;
    x[0] = std::numeric_limits<float>::quiet_NaN();
    if (acoustic_detail::log_softmax(x, 2, 3))
        return 7;
    const auto windows = acoustic_ctc_windows(1101);
    if (windows.size() != 3 || windows[0].left != 0 || windows[0].right != 550 || windows[1].left != 450 ||
        windows[1].right != 1050 || windows[1].core_begin != 500 || windows[1].core_end != 1000 ||
        windows[2].left != 950 || windows[2].right != 1101 || windows[2].core_begin != 1000 ||
        windows[2].core_end != 1101 || !acoustic_ctc_windows(0).empty() || !acoustic_ctc_windows(1501).empty())
        return 8;
    acoustic_output output;
    output.hidden = {1};
    if (acoustic_forward(w, {1}, output, error) || !output.hidden.empty() || error.empty())
        return 9;
    zero_acoustic zero;
    int stages = 0;
    acoustic_observer count = [&](const std::string&, int window, int rows, int width, const std::vector<float>& a) {
        if (window == 0 && rows > 0 && a.size() == size_t(rows) * width)
            ++stages;
    };
    if (!acoustic_forward(zero, std::vector<float>(160 * 9, 0.0f), output, error, count, 2) ||
        output.encoder_frames != 2 || output.hidden_frames != 4 || output.ctc_frames != 4 || stages != 41 ||
        output.hidden.size() != size_t(4 * acoustic_width) || output.log_probs.size() != size_t(4 * acoustic_vocab))
        return 10;
    for (float v : output.hidden)
        if (v != 0.0f)
            return 11;
    for (float v : output.log_probs)
        if (std::abs(v + std::log(float(acoustic_vocab))) > 2e-5f)
            return 12;
    zero.broken = true;
    if (acoustic_forward(zero, std::vector<float>(160 * 9, 0.0f), output, error) || !output.hidden.empty() ||
        !output.log_probs.empty() || error.empty())
        return 13;
    return 0;
}
