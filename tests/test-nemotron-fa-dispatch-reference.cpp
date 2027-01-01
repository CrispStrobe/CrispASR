#include "crispasr_aligner.h"
#include "crispasr_session.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <memory>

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
    // GGUF, companion, raw PCM, explicit units, output; optional Hybrid mode
    // and metadata-only invalid companion with the correct architecture.
    const bool hybrid = argc == 8 && std::string(argv[6]) == "hybrid-f32";
    if (argc != 6 && !hybrid)
        return 1;
    std::vector<float> audio;
    if (!read_f32(argv[3], audio))
        return 2;
    std::ifstream in(argv[4], std::ios::binary);
    std::vector<std::string> units;
    std::string line, unit, transcript;
    while (std::getline(in, line)) {
        if (units.size() >= 3000 || !unhex(line, unit) || unit.find_first_of(" \t\r\n") != std::string::npos)
            return 3;
        if (!transcript.empty())
            transcript += ' ';
        transcript += unit;
        units.push_back(unit);
    }
    if (!in.eof() || units.empty())
        return 4;
    using result_ptr = std::unique_ptr<crispasr_align_result, decltype(&crispasr_align_result_free)>;
    auto align = [&](const char* model, int64_t offset, int threads, int n) {
        auto* result = hybrid ? crispasr_align_words_nemotron_hybrid_f32_abi(model, argv[2], transcript.c_str(),
                                                                             audio.data(), n, offset, threads)
                              : crispasr_align_words_abi(model, transcript.c_str(), audio.data(), n, offset, threads);
        return result_ptr(result, crispasr_align_result_free);
    };
    const int n = int(audio.size());
    if (align(argv[2], 0, 4, n) || align(argv[1], 0, 4, 120 * 16000 + 1) ||
        align(argv[1], std::numeric_limits<int64_t>::max(), 4, n))
        return 5;
    auto first = align(argv[1], 0, 4, n);
    if (!first || crispasr_align_result_n_words(first.get()) != int(units.size()))
        return 6;
    auto second = align(argv[1], 123, 4, n);
    if (!second || crispasr_align_result_n_words(second.get()) != int(units.size()))
        return 7;
    if (hybrid) {
        auto with_companion = [&](const char* companion) {
            return result_ptr(crispasr_align_words_nemotron_hybrid_f32_abi(argv[1], companion, transcript.c_str(),
                                                                           audio.data(), n, 0, 4),
                              crispasr_align_result_free);
        };
        // With a hot cache, a failed companion path must never reuse the
        // earlier model, including a different file of the right architecture.
        if (with_companion(nullptr) || with_companion(argv[1]) || with_companion(argv[7]))
            return 13;
        auto original = result_ptr(crispasr_align_words_abi(argv[1], transcript.c_str(), audio.data(), n, 0, 4),
                                   crispasr_align_result_free);
        if (!original || crispasr_align_result_n_words(original.get()) != int(units.size()))
            return 14;
        auto hybrid_again = align(argv[1], 0, 4, n);
        if (!hybrid_again || crispasr_align_result_n_words(hybrid_again.get()) != int(units.size()))
            return 15;
        for (int i = 0; i < int(units.size()); ++i)
            if (crispasr_align_result_word_t0(hybrid_again.get(), i) != crispasr_align_result_word_t0(first.get(), i) ||
                crispasr_align_result_word_t1(hybrid_again.get(), i) != crispasr_align_result_word_t1(first.get(), i))
                return 16;
    }
    // Rebuild using a different thread count, check shared grouping and cache reset.
    auto shared = hybrid ? crispasr_align_words_nemotron_hybrid_f32(argv[1], argv[2], transcript, audio.data(), n, 0, 2)
                         : crispasr_align_words(argv[1], transcript, audio.data(), n, 0, 2);
    crispasr_aligner_free_cache();
    if (shared.size() != units.size())
        return 8;
    const auto segments = crispasr_group_aligned_segments(units, shared);
    if (segments.size() != units.size())
        return 9;
    std::ofstream out(argv[5], std::ios::binary);
    if (!out)
        return 10;
    int64_t previous = 0;
    for (int i = 0; i < int(units.size()); ++i) {
        const auto start = crispasr_align_result_word_t0(first.get(), i);
        const auto end = crispasr_align_result_word_t1(first.get(), i);
        if (units[i] != crispasr_align_result_word_text(first.get(), i) ||
            units[i] != crispasr_align_result_word_text(second.get(), i) ||
            crispasr_align_result_n_characters(first.get(), i) != 0 || start < previous || start >= end ||
            end > n / 160 || crispasr_align_result_word_t0(second.get(), i) != start + 123 ||
            crispasr_align_result_word_t1(second.get(), i) != end + 123 || shared[i].text != units[i] ||
            shared[i].t0_cs != start || shared[i].t1_cs != end || segments[i].word_begin != size_t(i) ||
            segments[i].word_end != size_t(i + 1) || segments[i].t0_cs != start || segments[i].t1_cs != end)
            return 11;
        out << hex(units[i]) << ' ' << start << ' ' << end << '\n';
        previous = end;
    }
    return out ? 0 : 12;
}
