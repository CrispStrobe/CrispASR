// File-level benchmark. Both paths use the same pinned shared library.
// Read the fixture and load each model once, outside the decode intervals.
#include "tinyasr.h"
#include "tinyasr_runtime.h"
#include "core/wav_reader.h"
#include "json.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
using crispasr_tinyasr::Model;
using crispasr_tinyasr::Segment;

constexpr int threads = 2;
constexpr int beam = 4;
constexpr int rate = 16000;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void require(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}

std::vector<std::string> direct(const tinyasr_models* model, const char* language, const std::vector<float>& pcm) {
    char error[512] = {};
    std::unique_ptr<tinyasr_file, decltype(&tinyasr_file_free)> file(
        tinyasr_file_new(model, language, beam, error, sizeof(error)), tinyasr_file_free);
    require(file != nullptr, error);
    std::vector<std::string> results;
    const auto drain = [&] {
        while (const char* json = tinyasr_file_next(file.get()))
            results.emplace_back(json);
    };
    for (size_t i = 0; i < pcm.size(); i += rate) {
        tinyasr_file_push(file.get(), pcm.data() + i, std::min<size_t>(rate, pcm.size() - i));
        drain();
    }
    tinyasr_file_finish(file.get());
    drain();
    return results;
}

Json adapter_output(const std::vector<Segment>& segments) {
    auto output = Json::array();
    for (const auto& segment : segments) {
        auto words = Json::array();
        for (const auto& word : segment.words)
            words.push_back({{"text", word.text}, {"start_cs", word.start_cs}, {"end_cs", word.end_cs}});
        output.push_back({{"text", segment.text}, {"words", words}});
    }
    return output;
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 5, "usage: tinyasr-file-bench model.tzf silero_vad.onnx audio.wav language");
        require(tinyasr_version() == 10, "unexpected TinyASR C API version");
        std::vector<float> pcm;
        int sample_rate = 0;
        require(crispasr::core::read_wav_mono_pcm16(argv[3], pcm, sample_rate) && sample_rate == rate && !pcm.empty() &&
                    pcm.size() <= 60 * rate,
                "expected up to 60 seconds of 16 kHz PCM16");
        const std::string language = argv[4];
        char error[512] = {};
        auto start = Clock::now();
        std::unique_ptr<tinyasr_models, decltype(&tinyasr_free)> provider(
            tinyasr_load_file(argv[1], argv[2], error, sizeof(error)), tinyasr_free);
        require(provider != nullptr, error);
        tinyasr_set_threads(provider.get(), threads);
        const double direct_load_ms = elapsed_ms(start);
        std::string detail;
        start = Clock::now();
        auto adapter = Model::load(argv[1], threads, detail);
        require(adapter != nullptr, detail);
        const double adapter_load_ms = elapsed_ms(start);
        Json report = {{"threads", threads},
                       {"beam", beam},
                       {"n_samples", pcm.size()},
                       {"direct_load_ms", direct_load_ms},
                       {"adapter_load_ms", adapter_load_ms}};
        auto runs = Json::array();
        // One cold pair, then eight adjacent pairs with alternating order.
        for (int pair = -1; pair < 8; ++pair) {
            for (int step = 0; step < 2; ++step) {
                const bool raw = (pair > 0 && pair % 2) ? step == 1 : step == 0;
                if (raw) {
                    start = Clock::now();
                    auto words = direct(provider.get(), argv[4], pcm);
                    const double ms = elapsed_ms(start);
                    require(!words.empty(), "empty direct transcription");
                    runs.push_back({{"pair", pair}, {"arm", "direct"}, {"ms", ms}, {"output", words}});
                } else {
                    std::vector<Segment> segments;
                    start = Clock::now();
                    const bool ok = adapter->transcribe(pcm.data(), static_cast<int>(pcm.size()), language, beam, "",
                                                        segments, detail);
                    const double ms = elapsed_ms(start);
                    require(ok, detail);
                    require(!segments.empty(), "empty adapter transcription");
                    runs.push_back(
                        {{"pair", pair}, {"arm", "adapter"}, {"ms", ms}, {"output", adapter_output(segments)}});
                }
            }
        }
        report["runs"] = std::move(runs);
        std::cout << report.dump() << '\n';
    } catch (const std::exception& e) {
        std::cerr << "TinyASR file benchmark: " << e.what() << '\n';
        return 1;
    }
}
