// pokka_tts_stub.cpp -- placeholder runtime for the Pokka TTS C API (src/pokka_tts.h).
//
// Stage 1 of the Pokka port ships the converter, the reference dumper, the C++ text frontend and the
// integration scaffolding; the runtime graph (backbone, flow head, Vocos) lands as src/pokka_tts.cpp,
// which src/CMakeLists.txt compiles INSTEAD of this file as soon as it exists. Until then every entry
// point fails cleanly: init returns NULL with a message, everything else reports "no context".

#include "pokka_tts.h"

#include <cstdio>
#include <cstdlib>

extern "C" {

struct pokka_tts_context {
    int unused;
};

struct pokka_tts_context_params pokka_tts_context_default_params(void) {
    pokka_tts_context_params p{};
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = true;
    p.temperature = 0.25f;
    p.seed = 470;
    p.eos_threshold = -4.0f;
    p.min_steps_before_eos = 6;
    p.steps_after_eos = 2;
    p.max_steps = 300;
    p.max_tokens_per_chunk = 280;
    p.min_tokens_per_chunk = 25;
    p.trim_silence = true;
    p.pause_samples = 5280;
    p.paragraph_pause_samples = 10800;
    p.edge_fade_samples = 120;
    return p;
}

struct pokka_tts_context* pokka_tts_init_from_file(const char* path_model, struct pokka_tts_context_params params) {
    (void)params;
    std::fprintf(stderr,
                 "pokka-tts: '%s': the Pokka runtime is not implemented in this build yet (stage 1 ships the "
                 "converter, reference dumper and text frontend; see docs/pokka/PLAN.md)\n",
                 path_model ? path_model : "(null)");
    return nullptr;
}

void pokka_tts_free(struct pokka_tts_context* ctx) {
    std::free(ctx);
}

int pokka_tts_n_voices(struct pokka_tts_context*) {
    return 0;
}
const char* pokka_tts_voice_id(struct pokka_tts_context*, int) {
    return nullptr;
}
const char* pokka_tts_voice_info(struct pokka_tts_context*, int) {
    return nullptr;
}
int pokka_tts_set_voice(struct pokka_tts_context*, const char*, const char*) {
    return -1;
}
int pokka_tts_set_voice_pcm(struct pokka_tts_context*, const float*, int) {
    return -1;
}
int pokka_tts_set_voice_latents(struct pokka_tts_context*, const float*, int) {
    return -1;
}
float* pokka_tts_encode_voice(struct pokka_tts_context*, const float*, int, int* out_n_frames) {
    if (out_n_frames) {
        *out_n_frames = 0;
    }
    return nullptr;
}
int pokka_tts_encode_text(struct pokka_tts_context*, const char*, const char*, const char*, int32_t*, int) {
    return -1;
}
float* pokka_tts_synthesize(struct pokka_tts_context*, const char*, const char*, const char*, int* out_n_samples) {
    if (out_n_samples) {
        *out_n_samples = 0;
    }
    return nullptr;
}
float* pokka_tts_synthesize_tokens(struct pokka_tts_context*, const int32_t*, int, uint64_t, int* out_n_samples,
                                   int* out_n_frames) {
    if (out_n_samples) {
        *out_n_samples = 0;
    }
    if (out_n_frames) {
        *out_n_frames = 0;
    }
    return nullptr;
}
void pokka_tts_pcm_free(float* pcm) {
    std::free(pcm);
}
void pokka_tts_set_temperature(struct pokka_tts_context*, float) {}
void pokka_tts_set_seed(struct pokka_tts_context*, uint64_t) {}
int pokka_tts_sample_rate(struct pokka_tts_context*) {
    return 24000;
}
float* pokka_tts_run_staged(struct pokka_tts_context*, const int32_t*, int, const float*, int, const float*, int,
                            const float*, int, int, pokka_tts_stage_cb, void*, int* out_n_samples) {
    if (out_n_samples) {
        *out_n_samples = 0;
    }
    return nullptr;
}

} // extern "C"
