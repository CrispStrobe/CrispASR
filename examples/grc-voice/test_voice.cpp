// Optional regression test. Pass a packed Greek CFVOICE1 model as argv[1].
#include "mms_grc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Audio = std::vector<float>;
using Pcm = std::unique_ptr<float, decltype(&std::free)>;

void check(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}

Audio speak(const mms_grc_context* ctx, const std::string& text, int expected = -1) {
    int count = -1;
    Pcm pcm(mms_grc_synthesize(ctx, text.c_str(), &count), std::free);
    check(pcm && count > 0 && (expected < 0 || count == expected),
          text + " expected " + std::to_string(expected) + " samples, got " + std::to_string(count));
    Audio samples(pcm.get(), pcm.get() + count);
    check(std::all_of(samples.begin(), samples.end(), [](float v) { return std::isfinite(v) && std::abs(v) <= 1; }),
          "Invalid PCM for " + text);
    check(std::any_of(samples.begin(), samples.end(), [](float v) { return std::abs(v) > 0.0001f; }),
          "Silent PCM for " + text);
    return samples;
}

void reject(const mms_grc_context* ctx, const char* text) {
    int count = -1;
    Pcm pcm(mms_grc_synthesize(ctx, text, &count), std::free);
    check(!pcm && count == 0, std::string("Expected rejection of ") + (text ? text : "<null>"));
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: test_voice MODEL\n");
        return 2;
    }
    try {
        static_assert(MMS_GRC_SAMPLE_RATE == 24000);
        std::unique_ptr<mms_grc_context, decltype(&mms_grc_free)> ctx(mms_grc_init_from_file(argv[1]), mms_grc_free);
        check(bool(ctx), "Failed to open Greek model");
        const auto* model = ctx.get();
        speak(model, u8"Ἐν ἀρχῇ ἦν ὁ λόγος.", 53760);
        auto phrase = speak(model, u8"ἄνθρωπος καὶ θεός", 56576);
        check(phrase == speak(model, u8"ἄνθρωποΣ καὶ θεόΣ", 56576), "Word-final capital sigma changed the PCM");
        speak(model, u8"Μῆνιν ἄειδε θεὰ Πηληϊάδεω Ἀχιλῆος", 83456);

        const std::string greeting = u8"χαῖρε";
        auto reference = speak(model, greeting, 34560);
        check(reference == speak(model, greeting, 34560), "Repeated synthesis changed the PCM");
        check(reference == speak(model, u8"χαι\u0342ρε", 34560), "NFC and NFD audio differ");
        check(reference == speak(model, u8"ΧΑΙ\u0342ΡΕ", 34560), "Uppercase and lowercase audio differ");

        const std::string second = u8"θεός";
        auto tail = speak(model, second);
        Audio separate = reference;
        separate.insert(separate.end(), tail.begin(), tail.end());
        for (auto sep : {". ", "! ", "? ", "... ", "\n", "\n\n", "\r\n", ".\t", ".   "}) {
            check(speak(model, greeting + sep + second) == separate,
                  std::string("Incorrect sentence boundary for ") + sep);
        }
        auto joined = speak(model, greeting + " " + second);
        check(joined != separate, "Ordinary space started a new sentence");
        for (auto sep : {", ", u8"· ", "; ", ": ", u8"… ", u8"· ", u8"; ", "\r", "\t", u8"\u2028", ".\" ", ".) ",
                         u8".» ", u8"。 "}) {
            check(speak(model, greeting + sep + second) == joined,
                  std::string("Unexpected sentence boundary for ") + sep);
        }
        check(speak(model, greeting + "." + second) != separate, "Period without whitespace split the sentence");
        check(speak(model, greeting + "...!?") == reference, "Trailing punctuation changed the audio");

        reject(model, nullptr);
        reject(model, ".!? \n...");
        reject(model, u8"χαῖρε. 中");
        reject(model, "");
        reject(model, " \n\t ");
        reject(model, "\xc0\xaf");
        reject(model, "\xe1\xbc");
        reject(model, u8"χαῖρε中");
        reject(nullptr, greeting.c_str());

        std::string oversized;
        for (int i = 0; i < 255; ++i)
            oversized += u8"α";
        reject(model, oversized.c_str());

        std::string repeated = greeting;
        for (int i = 1; i < 43; ++i)
            repeated += " " + greeting;
        speak(model, repeated, 324352);

        // 170 + 170 + 168 letters, two spaces and BOS/EOS fill all 512 IDs.
        std::string stem;
        for (int i = 0; i < 33; ++i)
            stem += greeting;
        const auto word = stem + greeting;
        const auto first = word + " " + word + " " + stem + u8"καὶ";
        int n = 0;
        Pcm prefix(mms_grc_synthesize(model, first.c_str(), &n), std::free);
        check(prefix && n > 0, "Failed to synthesize a full 512-token chunk");
        auto combined = speak(model, first + " " + greeting, n + 34560);
        check(std::equal(prefix.get(), prefix.get() + n, combined.begin()), "Split changed the first chunk");
        check(std::equal(reference.begin(), reference.end(), combined.begin() + n), "Split changed the last word");
        std::puts("Greek voice regressions passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_voice: %s\n", e.what());
        return 1;
    }
}
