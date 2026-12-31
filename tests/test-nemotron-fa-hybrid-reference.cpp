#include "nemotron_fa_hybrid.h"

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
    if (argc != 2)
        return 1;
    const std::string dir = argv[1];
    std::ifstream spec(dir + "/spec.txt");
    int endpoint, frames, vocab, blank, tokens, words, ticks;
    if (!(spec >> endpoint >> frames >> vocab >> blank >> tokens >> words >> ticks) ||
        (endpoint != 0 && endpoint != 1) || frames <= 0 || frames > 3000 || vocab <= 1 || vocab > 30000 || blank < 0 ||
        blank >= vocab || tokens <= 0 || tokens > frames || words <= 0 || words > tokens || ticks <= 0 || ticks > 12000)
        return 2;
    std::vector<int> ids(tokens);
    std::vector<nemotron_fa::word_cut> cuts(words);
    for (auto& id : ids)
        if (!(spec >> id))
            return 3;
    for (auto& cut : cuts)
        if (!(spec >> cut.begin >> cut.end >> cut.first_content))
            return 4;
    nemotron_fa::hybrid_dense_scores dense;
    dense.words = words;
    dense.ticks = ticks;
    const int k = endpoint == 0 ? 33 : 61;
    const size_t count = size_t(words) * k;
    std::vector<float> logits, adaptive;
    std::vector<uint8_t> valid;
    std::vector<double> times, raw_start, raw_end, lower, upper, fallback;
    if (!read(dir + "/global.f32", size_t(ticks) * 2, dense.global) ||
        !read(dir + "/conditioned.f32", size_t(words) * 2 * ticks, dense.conditioned) ||
        !read(dir + "/local.f32", count, logits) || !read(dir + "/valid.u8", count, valid) ||
        !read(dir + "/times.f64", count, times) || !read(dir + "/raw_start.f64", words, raw_start) ||
        !read(dir + "/raw_end.f64", words, raw_end) || !read(dir + "/lower.f64", words, lower) ||
        !read(dir + "/upper.f64", words, upper) || !read(dir + "/fallback.f64", words, fallback) ||
        !read(dir + "/adaptive.f32", size_t(words) * 4, adaptive))
        return 5;
    std::string error;
    if (endpoint == 0) {
        std::vector<int> centers(raw_start.begin(), raw_start.end());
        std::vector<float> logp;
        std::vector<double> scores;
        std::vector<ctc_label_span> spans;
        if (!read(dir + "/logp.f32", size_t(frames) * vocab, logp) ||
            !nemotron_fa::hybrid_boundary_scores(dense, frames, centers, logits, valid, scores, error) ||
            !nemotron_fa::hybrid_ctc_path(logp, frames, vocab, blank, ids, cuts, scores, spans, error)) {
            std::cerr << error << '\n';
            return 6;
        }
        std::vector<int> path;
        for (const auto& span : spans) {
            path.push_back(span.start);
            path.push_back(span.end);
        }
        if (!write(dir + "/boundary.f64", scores) || !write(dir + "/path.i32", path))
            return 7;
    }
    std::vector<double> interpolated;
    nemotron_fa::hybrid_fusion_batch batch;
    std::vector<float> mean, median, p, q;
    if (!nemotron_fa::hybrid_dense_at(dense, endpoint, k, times, interpolated, error) ||
        !nemotron_fa::hybrid_fusion_features(endpoint, words, logits, interpolated, valid, times, raw_start, raw_end,
                                             lower, upper, fallback, batch, error) ||
        !nemotron_fa::hybrid_fusion_apply(batch, adaptive, nemotron_fa::hybrid_fusion_method::mean, mean, p, error) ||
        !nemotron_fa::hybrid_fusion_apply(batch, adaptive, nemotron_fa::hybrid_fusion_method::median, median, q,
                                          error)) {
        std::cerr << error << '\n';
        return 8;
    }
    if (!write(dir + "/interpolated.f64", interpolated) || !write(dir + "/norm_local.f32", batch.local) ||
        !write(dir + "/norm_dense.f32", batch.dense) || !write(dir + "/features.f32", batch.features) ||
        !write(dir + "/mask.u8", batch.valid) || !write(dir + "/bad.u8", batch.bad) ||
        !write(dir + "/mean.f32", mean) || !write(dir + "/median.f32", median) ||
        !write(dir + "/probabilities.f32", p) || !write(dir + "/median_probabilities.f32", q))
        return 9;
    return 0;
}
