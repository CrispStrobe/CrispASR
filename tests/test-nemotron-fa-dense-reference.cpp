#include "nemotron_fa_hybrid_gguf.h"

#include <fstream>
#include <iostream>

namespace {
template <typename T> bool read(const std::string& path, size_t count, std::vector<T>& data) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto bytes = in.tellg();
    if (!in || bytes < 0 || size_t(bytes) != count * sizeof(T))
        return false;
    data.resize(count);
    in.seekg(0);
    return bool(in.read(reinterpret_cast<char*>(data.data()), bytes));
}

template <typename T> bool write(const std::string& path, const std::vector<T>& data) {
    std::ofstream out(path, std::ios::binary);
    return bool(out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * sizeof(T))));
}
} // namespace

int main(int argc, char** argv) {
    using namespace nemotron_fa;
    if (argc != 3)
        return 1;
    const std::string dir = argv[2];
    std::ifstream spec(dir + "/spec.txt");
    int frames, tokens, words, samples;
    if (!(spec >> frames >> tokens >> words >> samples) || frames <= 0 || frames > 3000 || tokens <= 0 ||
        tokens > frames || words <= 0 || words > tokens || samples <= 0 || samples > 1920000)
        return 2;
    std::vector<word_cut> cuts(words);
    std::vector<ctc_label_span> spans(tokens);
    for (auto& cut : cuts)
        if (!(spec >> cut.begin >> cut.end >> cut.first_content))
            return 3;
    for (auto& span : spans)
        if (!(spec >> span.start >> span.end))
            return 4;
    std::vector<float> audio, hidden;
    if (!read(dir + "/audio.f32", samples, audio) ||
        !read(dir + "/hidden.f32", size_t(frames) * local_context_width, hidden))
        return 5;
    gguf_hybrid weights;
    std::string error;
    if (!weights.load(argv[1], 4, error)) {
        std::cerr << error << '\n';
        return 6;
    }
    const auto* mean = weights.get("dense.mean", {80});
    const auto* stddev = weights.get("dense.std", {80});
    local_timeline timeline;
    hybrid_dense_input input;
    hybrid_dense_scores dense;
    if (!mean || !stddev || !make_local_timeline(audio, timeline, error) ||
        !make_hybrid_dense_input(timeline, audio.size(), hidden, frames, cuts, spans,
                                 std::vector<float>(mean, mean + 80), std::vector<float>(stddev, stddev + 80), input,
                                 error) ||
        !hybrid_dense_forward_f32(weights, input, dense, error)) {
        std::cerr << error << '\n';
        return 7;
    }
    if (!write(dir + "/timeline.f32", timeline.values) || !write(dir + "/mel.f32", input.mel) ||
        !write(dir + "/padded_hidden.f32", input.hidden) || !write(dir + "/context.f32", input.context) ||
        !write(dir + "/valid.u8", input.valid) || !write(dir + "/global.f32", dense.global) ||
        !write(dir + "/conditioned.f32", dense.conditioned))
        return 8;
    for (int endpoint = 0; endpoint < 2; ++endpoint) {
        const std::string base = dir + (endpoint == 0 ? "/start-" : "/end-");
        const int candidates = endpoint == 0 ? 33 : 61;
        const size_t count = size_t(words) * candidates;
        std::vector<float> logits, adaptive, predicted, probabilities;
        std::vector<uint8_t> valid;
        std::vector<double> times, raw_start, raw_end, lower, upper, fallback, interpolated;
        if (!read(base + "local.f32", count, logits) || !read(base + "valid.u8", count, valid) ||
            !read(base + "times.f64", count, times) || !read(base + "raw_start.f64", words, raw_start) ||
            !read(base + "raw_end.f64", words, raw_end) || !read(base + "lower.f64", words, lower) ||
            !read(base + "upper.f64", words, upper) || !read(base + "fallback.f64", words, fallback))
            return 9;
        hybrid_fusion_batch batch;
        hybrid_fusion_method method;
        if (!weights.fusion_method(endpoint, method) ||
            !hybrid_dense_at(dense, endpoint, candidates, times, interpolated, error) ||
            !hybrid_fusion_features(endpoint, words, logits, interpolated, valid, times, raw_start, raw_end, lower,
                                    upper, fallback, batch, error) ||
            !hybrid_fusion_forward(weights, batch, method, adaptive, predicted, probabilities, error)) {
            std::cerr << error << '\n';
            return 10;
        }
        if (!write(base + "interpolated.f64", interpolated) || !write(base + "features.f32", batch.features) ||
            !write(base + "adaptive.f32", adaptive) || !write(base + "predicted.f32", predicted) ||
            !write(base + "probabilities.f32", probabilities))
            return 11;
    }
    return 0;
}
