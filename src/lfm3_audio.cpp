// src/lfm3_audio.cpp — LiquidAI LFM3-Audio ggml runtime (#743). See lfm3_audio.h.

#include "lfm3_audio.h"

#include <cstdlib>
#include <cstring>
#include <string>

extern "C" struct lfm3_audio_context_params lfm3_audio_context_default_params(void) {
    lfm3_audio_context_params p{};
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = false;
    return p;
}

// Runtime implementation lands in a follow-up commit; until then every entry
// point fails cleanly so integration code can be built and exercised.
extern "C" struct lfm3_audio_context* lfm3_audio_init_from_file(const char*, struct lfm3_audio_context_params) {
    return nullptr;
}
extern "C" void lfm3_audio_free(struct lfm3_audio_context*) {}
extern "C" char* lfm3_audio_transcribe(struct lfm3_audio_context*, const float*, int, const char*, int) {
    return nullptr;
}
extern "C" char* lfm3_audio_asr_prompt(const char*) {
    return strdup("Perform ASR.");
}
extern "C" int lfm3_audio_n_mels(struct lfm3_audio_context*) {
    return 128;
}
extern "C" int lfm3_audio_sample_rate(struct lfm3_audio_context*) {
    return 16000;
}
extern "C" char* lfm3_audio_run_staged(struct lfm3_audio_context*, const float*, int, const char*, const float*, int,
                                       int, lfm3_audio_stage_cb, void*) {
    return nullptr;
}
