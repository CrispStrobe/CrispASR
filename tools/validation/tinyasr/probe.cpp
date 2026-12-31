#include "tinyasr_runtime.h"
#include "core/wav_reader.h"
#include "json.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>

using crispasr_tinyasr::Live;
using crispasr_tinyasr::Model;
using crispasr_tinyasr::Segment;

static void require(bool ok, const std::string& message) {
    if (!ok) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    require(argc == 4, "usage: probe pack.tzf 16k.wav language");
    require(Model::matches(argv[1]), "TZF autodetection failed");
    require(!Model::matches(argv[2]), "WAV misdetected as TZF");
    std::string error;
    auto model = Model::load(argv[1], 2, error);
    require(model != nullptr, error);
    std::string resolved;
    require(model->language(argv[3], resolved, error), error);
    require(!model->language("invalid-code", resolved, error), "accepted unsupported language");
    std::vector<float> pcm;
    int sample_rate = 0;
    require(crispasr::core::read_wav_mono_pcm16(argv[2], pcm, sample_rate) && sample_rate == 16000, "invalid fixture");

    std::vector<Segment> results;
    require(model->transcribe(pcm.data(), static_cast<int>(pcm.size()), argv[3], 4, "", results, error), error);
    nlohmann::json output;
    output["segments"] = nlohmann::json::array();
    for (const auto& segment : results) {
        nlohmann::json words = nlohmann::json::array();
        for (const auto& word : segment.words) {
            require(word.start_cs >= 0 && word.end_cs >= word.start_cs &&
                        word.end_cs <= static_cast<int64_t>((pcm.size() + 159) / 160),
                    "word timing outside the clip");
            words.push_back({{"text", word.text}, {"start_cs", word.start_cs}, {"end_cs", word.end_cs}});
        }
        output["segments"].push_back({{"text", segment.text}, {"words", words}});
    }
    require(!output["segments"].empty(), "empty recognition");
    require(!model->transcribe(pcm.data(), static_cast<int>(pcm.size()), "bad-code", 4, "", results, error),
            "unsupported language accepted during decode");

    Live live(model, argv[3], 4, "");
    for (int repeat = 0; repeat < 2; ++repeat) {
        require(live.reset(error), error);
        std::string transcript;
        int final = 0;
        int partial = 0;
        auto consume = [&](const std::string& text, bool finished) {
            if (finished) {
                ++final;
                transcript = text;
            } else if (!text.empty()) {
                ++partial;
            }
        };
        for (size_t pos = 0; pos < pcm.size(); pos += 1600) {
            const size_t count = std::min(pcm.size() - pos, static_cast<size_t>(1600));
            require(live.append(pcm.data() + pos, static_cast<int>(count), false, consume, error), error);
        }
        require(live.append(nullptr, 0, true, consume, error), error);
        require(final == 1 && !transcript.empty() && partial > 0, "missing live output");
        require(!live.append(nullptr, 0, true, consume, error), "stream accepted duplicate finish");
        // The upstream decoder spaces partials using measured decode time.
        // Each run must finish once, and reset must not carry over any text.
        if (repeat)
            require(output["live"] == transcript, "stream reset changed final text");
        output["live"] = transcript;
        output["partials"].push_back(partial);
    }
    std::cout << output.dump() << '\n';
}
