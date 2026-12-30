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
    if (argc != 3 && argc != 6)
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
    return 0;
}
