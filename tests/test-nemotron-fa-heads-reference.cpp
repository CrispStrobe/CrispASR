#include "nemotron_fa_heads_gguf.h"

#include <algorithm>
#include <fstream>
#include <iostream>

namespace {
bool read_f32(const char* path, std::vector<float>& data, size_t max_elements) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = in.tellg();
    if (!in || bytes <= 0 || bytes % sizeof(float) || size_t(bytes) / sizeof(float) > max_elements)
        return false;
    data.resize(size_t(bytes) / sizeof(float));
    in.seekg(0);
    return bool(in.read(reinterpret_cast<char*>(data.data()), bytes));
}

template <typename T> bool write(const std::string& path, const std::vector<T>& data) {
    std::ofstream out(path, std::ios::binary);
    return bool(out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * sizeof(T))));
}
} // namespace

int main(int argc, char** argv) {
    // gguf, audio.f32, spec.txt, logp.f32, hidden.f32, output_dir
    if (argc != 7)
        return 1;
    const std::string dir = argv[6];
    std::vector<float> audio, logp, hidden;
    std::ifstream spec(argv[3]);
    int frames, vocab, blank, tokens, words;
    if (!read_f32(argv[2], audio, 16000u * 30u) ||
        !(spec >> frames >> vocab >> blank >> tokens >> words) || frames <= 0 || frames > 750 ||
        vocab != 23863 || blank != 23862 || tokens <= 0 || tokens > frames || words <= 0 || words > 64 ||
        words > tokens)
        return 2;
    std::vector<int> ids(tokens);
    std::vector<nemotron_fa::word_cut> cuts(words);
    std::vector<ctc_label_span> spans(tokens);
    std::vector<nemotron_fa::local_interval> source_raw(words);
    for (auto& id : ids)
        if (!(spec >> id))
            return 3;
    for (auto& cut : cuts)
        if (!(spec >> cut.begin >> cut.end >> cut.first_content))
            return 4;
    for (auto& span : spans)
        if (!(spec >> span.start >> span.end))
            return 5;
    for (auto& interval : source_raw)
        if (!(spec >> interval.start >> interval.end))
            return 6;
    if (!read_f32(argv[4], logp, size_t(frames) * vocab) ||
        !read_f32(argv[5], hidden, size_t(frames) * nemotron_fa::local_context_width))
        return 7;
    nemotron_fa::gguf_local_heads weights;
    std::string error;
    if (!weights.load(argv[1], 4, error)) {
        std::cerr << error << '\n';
        return 8;
    }
    const auto* mean = weights.get("start.normalizer.mean", {91});
    const auto* stddev = weights.get("start.normalizer.std", {91});
    nemotron_fa::local_timeline timeline;
    nemotron_fa::start_features raw, prepared;
    nemotron_fa::start_logits start;
    std::vector<double> refined;
    if (!mean || !stddev || !nemotron_fa::make_local_timeline(audio, timeline, error) ||
        !nemotron_fa::make_start_features(timeline, audio.size(), logp, frames, vocab, blank, hidden, ids, cuts, spans,
                                        raw, error) ||
        !nemotron_fa::prepare_start_features(raw, {mean, mean + 91}, {stddev, stddev + 91}, prepared, error) ||
        !nemotron_fa::start_head_forward(weights, prepared, start, error) ||
        !nemotron_fa::decode_start_logits(prepared, start, refined, error)) {
        std::cerr << error << '\n';
        return 9;
    }
    std::vector<nemotron_fa::local_interval> native_raw(words), fixed_source, fixed_native;
    for (int w = 0; w < words; ++w)
        native_raw[w] = {refined[w], spans[cuts[w].end - 1].end * .04};
    const double duration = double(audio.size()) / 16000.0;
    nemotron_fa::end_features end_source, end_native;
    std::vector<float> source_logits, native_logits;
    std::vector<double> ends_source, ends_native;
    if (!nemotron_fa::repair_local_intervals(source_raw, duration, fixed_source, error) ||
        !nemotron_fa::repair_local_intervals(native_raw, duration, fixed_native, error) ||
        !nemotron_fa::make_end_features(timeline, audio.size(), logp, frames, vocab, blank, hidden, ids, cuts, spans,
                                      raw, fixed_source, end_source, error) ||
        !nemotron_fa::make_end_features(timeline, audio.size(), logp, frames, vocab, blank, hidden, ids, cuts, spans,
                                      raw, fixed_native, end_native, error) ||
        !nemotron_fa::end_head_forward(weights, end_source, source_logits, error) ||
        !nemotron_fa::end_head_forward(weights, end_native, native_logits, error) ||
        !nemotron_fa::decode_end_logits(end_source, source_logits, ends_source, error) ||
        !nemotron_fa::decode_end_logits(end_native, native_logits, ends_native, error)) {
        std::cerr << error << '\n';
        return 10;
    }
    std::vector<double> intervals;
    for (int w = 0; w < words; ++w) {
        const double a = fixed_native[w].start, limit = w + 1 < words ? fixed_native[w + 1].start : duration;
        intervals.push_back(a);
        intervals.push_back(std::max(a, std::min(ends_native[w], limit)));
    }
    if (!write(dir + "/start_offsets.f32", start.offsets) || !write(dir + "/start_activity.f32", start.activity) ||
        !write(dir + "/refined_starts.f64", refined) || !write(dir + "/end_source.f32", source_logits) ||
        !write(dir + "/end_source_times.f64", ends_source) || !write(dir + "/end_native.f32", native_logits) ||
        !write(dir + "/intervals.f64", intervals))
        return 11;
    return 0;
}
