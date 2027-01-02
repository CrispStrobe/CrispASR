#include "core/tinyasr_tdt_ko.h"
#include "core/ggml_cpu_backend.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <memory>

using namespace core_tinyasr;

namespace {

constexpr int width = 512;

void check(const char* stage, const ggml_tensor* tensor, const std::vector<float>& expected) {
    if (!ggml_is_contiguous(tensor) || ggml_nelements(tensor) != int64_t(expected.size()))
        throw std::runtime_error(std::string("wrong tensor layout at ") + stage);
    const auto* actual = static_cast<const float*>(tensor->data);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 2e-6f) {
            std::fprintf(stderr, "%s[%zu] got %.9g expected %.9g\n", stage, i, actual[i], expected[i]);
            throw std::runtime_error("Korean predictor stage mismatch");
        }
    }
}

// Exercise the real grouped layout and language slot with synthetic weights.
// Binary fractions isolate indexing errors from accumulation round-off.
void run() {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({24 << 20, nullptr, false}), ggml_free);
    auto* g = ctx.get();
    if (!g)
        throw std::runtime_error("ggml_init failed");
    std::map<std::string, ggml_tensor*> weights;
    const auto make = [&](const std::string& name, int n, int m = 1, int p = 1) {
        auto* t = ggml_new_tensor_3d(g, GGML_TYPE_F32, n, m, p);
        weights.emplace(name, t);
        auto* a = static_cast<float*>(t->data);
        for (int i = 0; i < n * m * p; ++i)
            a[i] = ((17 * i + i / 7) % 31 - 15) / 32.0f;
        return a;
    };
    const auto* emb = make("decoder.embedding.weight", width, 3104);
    const auto* conv = make("decoder.conv.weight", 3, 4, width);
    const auto* dw = make("decoder.conv2_dw.weight", 4, 1, width);
    const auto* bias = make("decoder.conv2_dw.bias", width);
    const auto* lang = make("lang_dec.weight", width, 16);
    const float scale = *make("decoder.conv2_gate.g", 1);
    // Each synthetic dense layer mixes two distinct inputs.
    const auto linear = [&](const std::string& key, int n, bool biased) {
        float* w = make(key + ".weight", n, width);
        const float* b = biased ? make(key + ".bias", width) : nullptr;
        std::fill_n(w, n * width, 0.0f);
        for (int o = 0; o < width; ++o) {
            w[n * o + (o * 3 + 1) % n] = -0.5f;
            w[n * o + (o * 7 + 4) % n] = 0.25f;
        }
        return [=](const std::vector<float>& x) {
            std::vector<float> y(width);
            for (int o = 0; o < width; ++o)
                y[o] = -0.5f * x[(o * 3 + 1) % n] + 0.25f * x[(o * 7 + 4) % n] + (b ? b[o] : 0.0f);
            return y;
        };
    };
    auto in = linear("decoder.conv2_in", width, true);
    auto out = linear("decoder.conv2_out", width / 2, false);
    auto proj = linear("joiner.decoder_proj", width, true);
    auto* ids = ggml_new_tensor_1d(g, GGML_TYPE_I32, 6);
    const auto find = [&](const std::string& name) { return weights.at(name); };
    try {
        build_ko_tdt_predictor(g, ggml_new_tensor_1d(g, GGML_TYPE_I32, 2), find);
        throw std::runtime_error("accepted a two-token context");
    } catch (const std::invalid_argument&) {
    }
    auto graph = build_ko_tdt_predictor(g, ids, find);
    auto* forward = ggml_new_graph(g);
    ggml_build_forward_expand(forward, graph.projected);

    for (const auto& context :
         {ko_tdt_context({}), ko_tdt_context({3103}), ko_tdt_context({5, 23, 7, 9, 21, 24, 3103})}) {
        std::copy(context.begin(), context.end(), static_cast<int32_t*>(ids->data));
        if (core_cpu_backend::compute(g, forward, 1) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("predictor graph execution failed");

        std::vector<float> rows, h(4 * width), depth(width);
        for (auto id : context)
            rows.insert(rows.end(), emb + width * id, emb + width * (id + 1));
        for (int o = 0; o < width; ++o) {
            depth[o] = bias[o];
            for (int t = 0; t < 4; ++t) {
                float sum = 0;
                for (int i = 0; i < 4; ++i)
                    for (int k = 0; k < 3; ++k)
                        sum += rows[(t + k) * width + (o / 4) * 4 + i] * conv[(o * 4 + i) * 3 + k];
                h[t * width + o] = std::max(sum, 0.0f);
                depth[o] += dw[4 * o + t] * h[t * width + o];
            }
        }
        const auto vg = in(depth);
        std::vector<float> mid(width / 2);
        for (int j = 0; j < width / 2; ++j) {
            const float gate = vg[width / 2 + j];
            mid[j] = vg[j] * (gate / (1.0f + std::exp(-gate)));
        }
        const auto residual = out(mid);
        std::vector<float> y(width), mixed(width);
        for (int o = 0; o < width; ++o) {
            y[o] = h[3 * width + o] + scale * residual[o];
            mixed[o] = y[o] + lang[o];
        }
        check("embedding", graph.embedding, rows);
        check("convolution", graph.convolution, h);
        check("depthwise", graph.depthwise, depth);
        check("value_gate", graph.value_gate, vg);
        check("gated", graph.gated, mid);
        check("residual", graph.residual, residual);
        check("decoder_y", graph.decoder_y, y);
        check("language", graph.language, {lang, lang + width});
        check("mixed", graph.mixed, mixed);
        check("projected", graph.projected, proj(mixed));
    }
}

} // namespace

int main() {
    using Context = std::array<int32_t, 6>;
    if (ko_tdt_context({}) != Context{} || ko_tdt_context({3103}) != Context{0, 0, 0, 0, 0, 3103} ||
        ko_tdt_context({5, 23, 7, 9, 21, 24, 3103}) != Context{23, 7, 9, 21, 24, 3103})
        return 1;
    for (int invalid : {-1, 0, 3104}) {
        try {
            ko_tdt_context({invalid});
            return 2;
        } catch (const std::invalid_argument&) {
        }
    }
    run();
    return 0;
}
