// Native fault injection for #815. Production functions are inserted by the
// Python harness. Backend stubs expose loader/inference failures and successes;
// they do not choose failure policy, generate fallback chunks, or swallow errors.
#include "crispasr_vad.h"
#include "core/audio_chunking.h"
#include "core/vad_failover.h"
#include "firered_vad.h"
#include "marblenet_vad.h"
#include "crispasr_vad_encdec.h"
#include "webrtc_vad.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#define CA_HAVE_MARBLENET_VAD 1
#define CA_HAVE_WVAD_ENCDEC 1
#define CA_HAVE_WEBRTC_VAD 1
static constexpr int EUPHON_VADR_HOP = 320;
static constexpr int CRISPASR_SAMPLE_RATE = 16000;

static std::string fault;
static int total_samples;
static int detected = 0;
static int finished = 0;
static int energy = 0;
static std::mutex g_silero_cache_mtx, g_firered_cache_mtx, g_marblenet_cache_mtx, g_encdec_cache_mtx;

struct firered_vad_context {};
struct marblenet_vad_context {};
struct whisper_vad_encdec_context {};
struct whisper_vad_context {
    int hop = 512;
    std::vector<float> probs;
};
struct whisper_vad_context_params {
    int n_threads = 1;
};
struct whisper_vad_params {
    float threshold = 0.5f;
    int min_speech_duration_ms = 250;
    int min_silence_duration_ms = 100;
    float speech_pad_ms = 30;
};
struct whisper_vad_segments {
    std::vector<std::pair<float, float>> spans;
};

static float speech_end() {
    return static_cast<float>(total_samples) / 16000 - 0.25f;
}
static bool euphon_vadr_is_model_file(const char*) {
    return false;
}
static whisper_vad_context_params whisper_vad_default_context_params() {
    return {};
}
static whisper_vad_params whisper_vad_default_params() {
    return {};
}
static void whisper_vad_free(whisper_vad_context* ctx) {
    delete ctx;
}
static whisper_vad_context* whisper_vad_init_from_file_with_params(const char* path, whisper_vad_context_params) {
    if (fault == "load")
        return nullptr;
    auto* out = new whisper_vad_context;
    if (std::string(path).find("euphon") != std::string::npos)
        out->hop = EUPHON_VADR_HOP;
    return out;
}
static whisper_vad_context* silero_vad_get_cached_locked(const char* path, int) {
    static whisper_vad_context ctx;
    ctx.hop = std::string(path).find("euphon") != std::string::npos ? EUPHON_VADR_HOP : 512;
    return fault == "load" ? nullptr : &ctx;
}
static firered_vad_context* firered_vad_get_cached_locked(const char*) {
    static firered_vad_context ctx;
    return fault == "load" ? nullptr : &ctx;
}
static marblenet_vad_context* marblenet_vad_get_cached_locked(const char*) {
    static marblenet_vad_context ctx;
    return fault == "load" ? nullptr : &ctx;
}
static whisper_vad_encdec_context* encdec_vad_get_cached_locked(const char*) {
    static whisper_vad_encdec_context ctx;
    return fault == "load" ? nullptr : &ctx;
}

template <typename Segment> static int infer_segments(Segment** out, int* count) {
    ++detected;
    *out = nullptr;
    *count = 0;
    if (fault == "empty")
        return 0;
    // Error returns may carry partial output. Production must discard it.
    *out = static_cast<Segment*>(std::malloc(sizeof(Segment)));
    if (!*out)
        std::abort();
    (*out)[0] = {0.25f, speech_end()};
    *count = 1;
    return fault == "detect" ? -1 : 0;
}

extern "C" int firered_vad_detect(firered_vad_context*, const float*, int, firered_vad_segment** out, int* count, float,
                                  float, float) {
    return infer_segments(out, count);
}
extern "C" int marblenet_vad_detect(marblenet_vad_context*, const float*, int, marblenet_vad_segment** out, int* count,
                                    float, float, float) {
    return infer_segments(out, count);
}
extern "C" int marblenet_vad_probs(marblenet_vad_context*, const float*, int, const float** out) {
    ++detected;
    *out = nullptr;
    if (fault == "detect")
        return -1;
    if (fault == "no-frames")
        return 0;
    static const float probability = 0.5f;
    *out = &probability;
    return 1;
}
extern "C" int whisper_vad_encdec_detect(whisper_vad_encdec_context*, const float*, int,
                                         whisper_vad_encdec_segment** out, int* count, float, float, float, float**,
                                         int*, float**, int*) {
    return infer_segments(out, count);
}
extern "C" int webrtc_vad_detect(const float*, int, webrtc_vad_segment** out, int* count, float, float, float, int) {
    return infer_segments(out, count);
}
static bool whisper_vad_detect_speech(whisper_vad_context* ctx, const float*, int samples) {
    ++detected;
    ctx->probs.assign(samples / ctx->hop, 0.5f);
    return fault != "detect";
}
static bool whisper_vad_detect_speech_continue(whisper_vad_context* ctx, const float* pcm, int samples) {
    if (fault == "continue") {
        ++detected;
        return false;
    }
    return whisper_vad_detect_speech(ctx, pcm, samples);
}
static float* whisper_vad_probs(whisper_vad_context* ctx) {
    return ctx->probs.data();
}
static int whisper_vad_n_probs(whisper_vad_context* ctx) {
    return static_cast<int>(ctx->probs.size());
}
static whisper_vad_segments* inferred_whisper_segments() {
    if (fault == "detect" || fault == "segment")
        return nullptr;
    auto* out = new whisper_vad_segments;
    if (fault != "empty")
        out->spans.push_back({25.0f, speech_end() * 100.0f});
    return out;
}
static whisper_vad_segments* crispasr_vad_segments_from_probs(const float*, int, int, whisper_vad_params) {
    return inferred_whisper_segments();
}
static whisper_vad_segments* whisper_vad_segments_from_samples(whisper_vad_context*, whisper_vad_params, const float*,
                                                               int) {
    ++detected;
    return inferred_whisper_segments();
}
static int whisper_vad_segments_n_segments(whisper_vad_segments* out) {
    return static_cast<int>(out->spans.size());
}
static float whisper_vad_segments_get_segment_t0(whisper_vad_segments* out, int i) {
    return out->spans[i].first;
}
static float whisper_vad_segments_get_segment_t1(whisper_vad_segments* out, int i) {
    return out->spans[i].second;
}
static void whisper_vad_free_segments(whisper_vad_segments* out) {
    delete out;
}

// PRODUCTION_HELPERS
// PRODUCTION_FINISH
// PRODUCTION_ENERGY

static std::vector<crispasr_audio_slice> finish_vad_slices(std::vector<crispasr_audio_slice> slices, const float* pcm,
                                                           int count, int rate, const crispasr_vad_options& opts) {
    ++finished;
    return production_finish_vad_slices(std::move(slices), pcm, count, rate, opts);
}
std::vector<crispasr_audio_slice> crispasr_energy_chunk_slices(const float* pcm, int count, int rate, int chunk,
                                                               float search) {
    ++energy;
    return production_energy_chunk_slices(pcm, count, rate, chunk, search);
}

// PRODUCTION_DISPATCH
// STREAM_SIGNATURE
// PRODUCTION_STREAM

static bool call_stream(crispasr_stream_vad* st, const float* pcm, int count, const char* path,
                        const crispasr_vad_options& opts, std::vector<crispasr_audio_slice>& out, bool* failed,
                        bool legacy) {
#if HAVE_STREAM_FAILURE_FLAG
    if (!legacy)
        return crispasr_stream_vad_slices(st, pcm, count, 0, 0, 16000, path, opts, out, failed);
#else
    (void)failed;
    (void)legacy;
#endif
    return crispasr_stream_vad_slices(st, pcm, count, 0, 0, 16000, path, opts, out);
}

struct whisper_params {
    bool vad = true;
    std::string vad_model;
    float vad_threshold = 0.5f;
    bool vad_threshold_explicit = false;
    int vad_min_speech_duration_ms = 250;
    int vad_min_silence_duration_ms = 100;
    int vad_speech_pad_ms = 30;
    int n_threads = 1;
};
static std::string crispasr_resolve_vad_model(const whisper_params& p) {
    return fault == "resolve" ? "" : p.vad_model;
}

// PRODUCTION_CLI
// PRODUCTION_ABI

static std::string model_path(const std::string& backend, bool missing) {
    const std::string prefix = missing ? "missing/" : "";
    if (backend == "euphon")
        return prefix + "euphon.gguf";
    if (backend == "pair")
        return prefix + "silero.bin+" + prefix + "euphon.gguf";
    if (backend == "firered")
        return prefix + "firered-vad.gguf";
    if (backend == "marblenet")
        return prefix + "marblenet-vad.gguf";
    if (backend == "encdec")
        return prefix + "whisper-vad.gguf";
    if (backend == "webrtc")
        return "webrtc";
    return prefix + "silero.bin";
}

int main(int argc, char** argv) {
    if (argc != 6)
        return 2;
    const std::string mode = argv[1], backend = argv[2], variant = argv[5];
    fault = argv[3];
    total_samples = std::stoi(argv[4]) * 16000;
    std::vector<float> pcm(total_samples, variant == "zero" ? 0.0f : 0.125f);
    const std::string path = model_path(backend, variant == "missing");
    std::vector<crispasr_audio_slice> slices;
    bool failed = false;
    int rc = 0;
    bool spans = false;
    bool closed = false;
    if (mode == "cli") {
        whisper_params p;
        p.vad_model = path;
        if (fault == "not-requested") {
            p.vad = false;
            p.vad_model.clear();
        }
        slices = crispasr_compute_audio_slices(pcm.data(), total_samples, 16000, 30, p, &failed);
    } else if (mode == "abi") {
        float* out = nullptr;
        rc = crispasr_vad_slices(path.c_str(), pcm.data(), total_samples, 16000, 0.5f, 250, 100, 0, 30, 1, &out);
        spans = out != nullptr;
        std::free(out);
    } else if (mode == "stream") {
        auto* st = crispasr_stream_vad_new();
        crispasr_vad_options opts;
        opts.chunk_seconds = 0;
        if (fault == "continue") {
            fault = "speech";
            if (!call_stream(st, pcm.data(), total_samples / 2, path.c_str(), opts, slices, &failed, false))
                return 3;
            fault = "continue";
            finished = detected = 0;
        }
        // A failure must also remove an existing caller output.
        slices = {{1, 2, 0, 0}};
        rc = call_stream(st, pcm.data(), total_samples, path.c_str(), opts, slices, &failed, variant == "legacy");
        closed = !st->ctx && st->path.empty() && st->probs.empty() && st->scored_until == -1;
        crispasr_stream_vad_free(st);
    } else {
        crispasr_vad_options opts;
        opts.chunk_seconds = 0;
        slices = crispasr_compute_vad_slices(pcm.data(), total_samples, 16000, path.c_str(), opts,
                                             variant == "null-flag" ? nullptr : &failed);
    }
    std::cout << "{\"failed\":" << failed << ",\"slices\":" << slices.size() << ",\"finished\":" << finished
              << ",\"energy\":" << energy << ",\"detected\":" << detected << ",\"rc\":" << rc << ",\"spans\":" << spans
              << ",\"closed\":" << closed << ",\"start\":" << (slices.empty() ? -1 : slices.front().start)
              << ",\"end\":" << (slices.empty() ? -1 : slices.back().end) << "}\n";
    return 0;
}
