#include "nemotron_fa_hybrid_pipeline_gguf.h"
#include "nemotron_fa_unicode.h"

#include <fstream>
#include <iomanip>
#include <iostream>

namespace {
bool read_f32(const char* path, std::vector<float>& data) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = in.tellg();
    if (!in || bytes <= 0 || bytes % sizeof(float) || size_t(bytes) / sizeof(float) > 16000u * 30u)
        return false;
    data.resize(size_t(bytes) / sizeof(float));
    in.seekg(0);
    return bool(in.read(reinterpret_cast<char*>(data.data()), bytes));
}

int nibble(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    return -1;
}

bool unhex(const std::string& hex, std::string& text) {
    text.clear();
    if (hex.empty() || hex.size() % 2 || hex.size() > 2 * 1024 * 1024)
        return false;
    for (size_t i = 0; i < hex.size(); i += 2) {
        const int hi = nibble(hex[i]), lo = nibble(hex[i + 1]);
        if (hi < 0 || lo < 0)
            return false;
        text.push_back(char((hi << 4) | lo));
    }
    return true;
}

std::string hex(const std::string& text) {
    static constexpr char alphabet[] = "0123456789abcdef";
    std::string out;
    for (unsigned char c : text) {
        out.push_back(alphabet[c >> 4]);
        out.push_back(alphabet[c & 15]);
    }
    return out;
}
} // namespace

int main(int argc, char** argv) {
    // Only the pinned model bundle, raw PCM, original explicit units and an
    // output path. No reference CTC/tokenizer/hidden arrays are accepted.
    if (argc != 6)
        return 1;
    std::vector<float> audio;
    std::vector<std::string> units;
    if (!read_f32(argv[3], audio))
        return 2;
    std::ifstream in(argv[4], std::ios::binary);
    if (!in)
        return 3;
    std::string line, unit, error;
    size_t bytes = 0;
    while (std::getline(in, line)) {
        if (units.size() >= 3000 || !unhex(line, unit) || unit.size() > 1024 * 1024 - bytes)
            return 4;
        bytes += unit.size();
        units.push_back(unit);
    }
    if (!in.eof() || units.empty())
        return 5;
    nemotron_fa::gguf_hybrid_diagnostic model;
    if (!model.load(argv[1], argv[2], 4, error)) {
        std::cerr << error << '\n';
        return 6;
    }
    // Force several batches on both captured utterances while preserving
    // the full shared context. The upstream capture uses its normal batch.
    nemotron_fa::hybrid_diagnostic_alignment diagnostic;
    if (!model.align(audio, units, 7, diagnostic, error)) {
        std::cerr << error << '\n';
        return 7;
    }
    const auto& result = diagnostic.alignment;
    std::ofstream out(argv[5], std::ios::binary);
    if (!out)
        return 8;
    out << std::setprecision(17);
    out << result.ctc_frames << ' ' << result.tokens.blank << ' ' << result.tokens.ids.size() << ' '
        << result.words.size() << ' ' << int(diagnostic.path_changed) << ' ' << nemotron_fa::tokenizer_unicode_version()
        << '\n';
    for (size_t i = 0; i < result.tokens.ids.size(); ++i)
        out << result.tokens.ids[i] << ' ' << result.token_spans[i].start << ' ' << result.token_spans[i].end << ' '
            << diagnostic.initial_path[i].start << ' ' << diagnostic.initial_path[i].end << '\n';
    for (size_t i = 0; i < result.words.size(); ++i) {
        const auto& word = result.words[i];
        const auto& cut = result.tokens.cuts[i];
        out << cut.begin << ' ' << cut.end << ' ' << cut.first_content << ' ' << word.start << ' ' << word.end << ' '
            << word.ctc_start << ' ' << word.ctc_end << ' ' << word.refined_start << ' ' << int(word.repaired) << ' '
            << hex(word.text) << ' ' << hex(result.tokens.cleaned[i]) << '\n';
    }
    return out ? 0 : 9;
}
