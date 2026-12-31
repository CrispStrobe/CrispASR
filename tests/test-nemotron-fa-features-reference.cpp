#include "nemotron_fa_features.h"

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
    if (argc != 3 && argc != 6 && argc != 7)
        return 1;
    std::vector<float> audio;
    if (!read_f32(argv[1], audio, 16000u * 120u))
        return 2;
    const std::string dir = argv[2];
    nemotron_fa::local_timeline timeline;
    std::string error;
    if (!nemotron_fa::make_local_timeline(audio, timeline, error)) {
        std::cerr << error << '\n';
        return 3;
    }
    if (!write(dir + "/timeline.f32", timeline.values))
        return 4;
    if (argc == 3)
        return 0;
    std::ifstream spec(argv[3]);
    int frames, vocab, blank, tokens, words;
    if (!(spec >> frames >> vocab >> blank >> tokens >> words) || frames <= 0 || frames > 3000 || vocab <= 1 ||
        vocab > 30000 || tokens <= 0 || tokens > frames || words <= 0 || words > tokens)
        return 5;
    std::vector<int> ids(tokens);
    std::vector<nemotron_fa::word_cut> cuts(words);
    std::vector<ctc_label_span> spans(tokens);
    for (auto& id : ids)
        if (!(spec >> id))
            return 6;
    for (auto& cut : cuts)
        if (!(spec >> cut.begin >> cut.end >> cut.first_content))
            return 7;
    for (auto& span : spans)
        if (!(spec >> span.start >> span.end))
            return 8;
    std::vector<float> logp, hidden;
    if (!read_f32(argv[4], logp, size_t(frames) * vocab) ||
        !read_f32(argv[5], hidden, size_t(frames) * nemotron_fa::local_context_width))
        return 9;
    nemotron_fa::start_features out;
    if (!nemotron_fa::make_start_features(timeline, audio.size(), logp, frames, vocab, blank, hidden, ids, cuts, spans,
                                          out, error)) {
        std::cerr << error << '\n';
        return 10;
    }
    if (!write(dir + "/audio_features.f32", out.audio) || !write(dir + "/context.f32", out.context) ||
        !write(dir + "/curves.f32", out.curves) || !write(dir + "/mask.u8", out.context_valid) ||
        !write(dir + "/activity_mask.u8", out.audio_valid) || !write(dir + "/centers.i32", out.centers_ms) ||
        !write(dir + "/peak_rel.i32", out.peak_rel_ms))
        return 11;
    if (argc == 6)
        return 0;
    std::vector<float> normalizer;
    std::vector<nemotron_fa::local_interval> raw(words);
    if (!read_f32(argv[6], normalizer, 2 * nemotron_fa::local_channels) ||
        normalizer.size() != 2 * nemotron_fa::local_channels)
        return 12;
    for (auto& interval : raw)
        if (!(spec >> interval.start >> interval.end))
            return 13;
    std::vector<nemotron_fa::local_interval> repaired;
    nemotron_fa::start_features prepared;
    nemotron_fa::end_features end;
    const auto mid = normalizer.begin() + nemotron_fa::local_channels;
    if (!nemotron_fa::prepare_start_features(out, {normalizer.begin(), mid}, {mid, normalizer.end()}, prepared,
                                             error) ||
        !nemotron_fa::repair_local_intervals(raw, double(audio.size()) / 16000, repaired, error) ||
        !nemotron_fa::make_end_features(timeline, audio.size(), logp, frames, vocab, blank, hidden, ids, cuts, spans,
                                        out, repaired, end, error)) {
        std::cerr << error << '\n';
        return 14;
    }
    std::vector<double> fixed;
    for (const auto& interval : repaired) {
        fixed.push_back(interval.start);
        fixed.push_back(interval.end);
    }
    if (!write(dir + "/prepared_audio.f32", prepared.audio) ||
        !write(dir + "/prepared_context.f32", prepared.context) ||
        !write(dir + "/prepared_curves.f32", prepared.curves) || !write(dir + "/repaired.f64", fixed) ||
        !write(dir + "/end_audio.f32", end.audio) || !write(dir + "/end_context.f32", end.context) ||
        !write(dir + "/end_flux.f32", end.flux) || !write(dir + "/end_valid.u8", end.candidate_valid) ||
        !write(dir + "/end_centers.i32", end.centers_ms) || !write(dir + "/end_lower.f64", end.lower_ms) ||
        !write(dir + "/end_upper.f64", end.upper_ms) || !write(dir + "/end_base.f64", end.base_ms))
        return 15;
    return 0;
}
