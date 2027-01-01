// Production Session VAD wrappers and stitching are inserted by the Python test.
// Only detector results and ASR output are injected; no model quality is claimed.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "crispasr_vad.h"

#define CA_EXPORT extern "C"
#define REQUIRE(condition)                                                                                             \
    do {                                                                                                               \
        if (!(condition)) {                                                                                            \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition);                                               \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (false)

// PRODUCTION_STRUCTS

struct crispasr_session {
    std::string backend = "injected-asr";
    bool hygiene_defer_merge = false;
};

static constexpr int SR = 16000;
static int vad_calls = 0, asr_calls = 0, hygiene_calls = 0;
static bool detector_failed = false, decoder_failed = false, asr_deferred = false;
static std::vector<crispasr_audio_slice> detector_slices;
static crispasr_vad_options detector_options;
static const float* asr_input = nullptr;
static std::vector<float> asr_audio;
static std::string asr_language;
static int64_t hygiene_first_t0 = -1;

std::vector<crispasr_audio_slice> crispasr_compute_vad_slices(const float*, int, int, const char*,
                                                              const crispasr_vad_options& opts, bool* failed) {
    ++vad_calls;
    detector_options = opts;
    if (failed)
        *failed = detector_failed;
    return detector_slices;
}

static crispasr_session_seg decoded_segment(int64_t start) {
    crispasr_session_seg seg;
    seg.text = "spoken";
    seg.t0 = start + 10;
    seg.t1 = start + 70;
    seg.words.push_back({"spoken", start + 20, start + 30, .75f, {}});
    seg.words.push_back({"untimed", -1, -1, .5f, {}});
    seg.tokens.push_back({"spoken", start + 20, start + 30, .75f, {}});
    seg.tokens.push_back({"untimed", -1, -1, .5f, {}});
    return seg;
}

CA_EXPORT crispasr_session_result* crispasr_session_transcribe_lang(crispasr_session* s, const float* pcm,
                                                                    int n_samples, const char* language) {
    ++asr_calls;
    asr_input = pcm;
    asr_audio.assign(pcm, pcm + n_samples);
    asr_language = language ? language : "";
    asr_deferred = s->hygiene_defer_merge;
    if (decoder_failed)
        return nullptr;
    auto* r = new crispasr_session_result;
    r->backend = s->backend;
    r->segments.push_back(decoded_segment(0));
    if (detector_slices.size() > 1)
        r->segments.push_back(decoded_segment(110));
    return r;
}

static void apply_session_hygiene(crispasr_session_result* r, bool include_merge) {
    REQUIRE(include_merge);
    ++hygiene_calls;
    hygiene_first_t0 = r->segments.empty() ? -1 : r->segments[0].t0;
}

// PRODUCTION_SHIFT
// PRODUCTION_STITCH
// PRODUCTION_WRAPPERS

using result_ptr = std::unique_ptr<crispasr_session_result>;

static void check_segment(const crispasr_session_seg& seg, int64_t offset) {
    REQUIRE(seg.t0 == offset + 10);
    REQUIRE(seg.t1 == offset + 70);
    REQUIRE(seg.words[0].t0 == offset + 20);
    REQUIRE(seg.words[0].t1 == offset + 30);
    REQUIRE(seg.tokens[0].t0 == offset + 20);
    REQUIRE(seg.tokens[0].t1 == offset + 30);
    REQUIRE(seg.words[1].t0 == -1 && seg.words[1].t1 == -1);
    REQUIRE(seg.tokens[1].t0 == -1 && seg.tokens[1].t1 == -1);
    REQUIRE(seg.words[0].p == .75f && seg.tokens[0].p == .75f);
}

int main(int argc, char** argv) {
    REQUIRE(argc == 2);
    const std::string scenario = argv[1];
    std::vector<float> pcm(5 * SR);
    for (size_t i = 0; i < pcm.size(); ++i)
        pcm[i] = (float)(i + 1) / (float)pcm.size();
    crispasr_session session;
    auto run = [&](const char* path = "euphon-fixture.gguf", const crispasr_vad_abi_opts* opts = nullptr) {
        return result_ptr(
            crispasr_session_transcribe_vad_lang(&session, pcm.data(), (int)pcm.size(), SR, path, opts, "de"));
    };

    if (scenario == "failure" || scenario == "failure-with-slices") {
        detector_failed = true;
        if (scenario == "failure-with-slices")
            detector_slices = {{SR, 2 * SR, 100, 200}};
        auto r = run();
        REQUIRE(!r);
        REQUIRE(vad_calls == 1 && asr_calls == 0);
        REQUIRE(!session.hygiene_defer_merge);
    } else if (scenario == "silence") {
        auto r = run();
        REQUIRE(r && r->segments.empty());
        REQUIRE(r->backend == session.backend);
        REQUIRE(r->logits.empty() && r->n_logit_frames == 0 && !r->looped);
        REQUIRE(vad_calls == 1 && asr_calls == 0);
    } else if (scenario == "absent-model") {
        for (const char* path : {static_cast<const char*>(nullptr), ""}) {
            auto r = run(path);
            REQUIRE(r && r->segments.size() == 1);
            REQUIRE(vad_calls == 0);
            REQUIRE(asr_input == pcm.data() && asr_audio == pcm);
            REQUIRE(asr_language == "de");
            check_segment(r->segments[0], 0);
        }
        REQUIRE(asr_calls == 2);
    } else if (scenario == "single") {
        detector_slices = {{SR, 2 * SR, 100, 200}};
        auto r = run();
        REQUIRE(r && r->segments.size() == 1);
        REQUIRE(vad_calls == 1 && asr_calls == 1);
        REQUIRE(asr_input == pcm.data() + SR && asr_audio.size() == SR);
        REQUIRE(asr_audio.front() == pcm[SR] && asr_audio.back() == pcm[2 * SR - 1]);
        REQUIRE(asr_language == "de");
        check_segment(r->segments[0], 100);
    } else if (scenario == "multiple") {
        detector_slices = {{SR, 2 * SR, 100, 200}, {3 * SR, 4 * SR, 300, 400}};
        auto r = run();
        REQUIRE(r && r->segments.size() == 2);
        REQUIRE(vad_calls == 1 && asr_calls == 1);
        REQUIRE(asr_audio.size() == 2 * SR + SR / 10);
        REQUIRE(asr_audio.front() == pcm[SR] && asr_audio[SR - 1] == pcm[2 * SR - 1]);
        for (int i = SR; i < SR + SR / 10; ++i)
            REQUIRE(asr_audio[i] == 0.0f);
        REQUIRE(asr_audio[SR + SR / 10] == pcm[3 * SR] && asr_audio.back() == pcm[4 * SR - 1]);
        REQUIRE(asr_language == "de");
        REQUIRE(asr_deferred && !session.hygiene_defer_merge);
        REQUIRE(hygiene_calls == 1 && hygiene_first_t0 == 110);
        check_segment(r->segments[0], 100);
        check_segment(r->segments[1], 300);
    } else if (scenario == "decode-error") {
        decoder_failed = true;
        detector_slices = {{SR, 2 * SR, 100, 200}, {3 * SR, 4 * SR, 300, 400}};
        for (bool previous : {false, true}) {
            session.hygiene_defer_merge = previous;
            auto r = run();
            REQUIRE(!r && session.hygiene_defer_merge == previous);
        }
        detector_slices.resize(1);
        auto r = run();
        REQUIRE(!r && vad_calls == 3 && asr_calls == 3 && hygiene_calls == 0);
    } else if (scenario == "defaults") {
        auto r = run();
        REQUIRE(detector_options.threshold == .5f && !detector_options.threshold_explicit);
        REQUIRE(detector_options.n_threads == 4 && detector_options.chunk_seconds == 30);
    } else if (scenario == "options") {
        crispasr_vad_abi_opts opts{.375f, 600, 900, 0, 7, 2};
        auto r = run("euphon-fixture.gguf", &opts);
        REQUIRE(detector_options.threshold == .375f);
        REQUIRE(detector_options.min_speech_duration_ms == 600);
        REQUIRE(detector_options.min_silence_duration_ms == 900 && detector_options.speech_pad_ms == 0);
        REQUIRE(detector_options.chunk_seconds == 7 && detector_options.n_threads == 2);
    } else if (scenario == "invalid") {
        REQUIRE(
            !crispasr_session_transcribe_vad_lang(nullptr, pcm.data(), (int)pcm.size(), SR, "euphon", nullptr, "de"));
        REQUIRE(!crispasr_session_transcribe_vad_lang(&session, nullptr, (int)pcm.size(), SR, "euphon", nullptr, "de"));
        REQUIRE(!crispasr_session_transcribe_vad_lang(&session, pcm.data(), 0, SR, "euphon", nullptr, "de"));
        REQUIRE(
            !crispasr_session_transcribe_vad_lang(&session, pcm.data(), (int)pcm.size(), 0, "euphon", nullptr, "de"));
        REQUIRE(vad_calls == 0 && asr_calls == 0);
    } else if (scenario == "legacy") {
        detector_failed = true;
        result_ptr failed(
            crispasr_session_transcribe_vad(&session, pcm.data(), (int)pcm.size(), SR, "euphon", nullptr));
        REQUIRE(!failed && asr_calls == 0);
        detector_failed = false;
        result_ptr silent(
            crispasr_session_transcribe_vad(&session, pcm.data(), (int)pcm.size(), SR, "euphon", nullptr));
        REQUIRE(silent && silent->segments.empty() && asr_calls == 0);
        detector_slices = {{SR, 2 * SR, 100, 200}};
        result_ptr speech(
            crispasr_session_transcribe_vad(&session, pcm.data(), (int)pcm.size(), SR, "euphon", nullptr));
        REQUIRE(speech && asr_calls == 1 && asr_language.empty());
        check_segment(speech->segments[0], 100);
    } else {
        REQUIRE(false);
    }
    return 0;
}
