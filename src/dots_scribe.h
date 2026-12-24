// dots_scribe.h — C API for dots-studio/dots.scribe-mini.
//
// Speaker-attributed, timestamped transcription of Mandarin and English
// meetings: who spoke, when, and what, overlaps included, in one pass over up
// to 40 minutes of audio (20 recommended). The network is Qwen3-ASR-1.7B's and
// runs on src/qwen3_asr.cpp; this layer adds the interleaved second markers,
// the fixed prompt, guarded JSON decoding and the segment parser
// (src/core/dots_scribe_format.h).
//
// GGUFs come from models/convert-dots-scribe-to-gguf.py.

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct dots_scribe_context;

struct dots_scribe_params {
    int n_threads;
    int verbosity; // 0 = silent, 1 = normal, 2 = verbose
    bool use_gpu;
    bool flash_attn;
};

struct dots_scribe_segment {
    int64_t t0_cs; // centiseconds from the start of the audio
    int64_t t1_cs;
    int speaker_id;   // from 1, in order of first appearance
    int window;       // 0, or the pass this came from when the audio was split
    const char* text; // UTF-8, owned by the result
};

struct dots_scribe_result {
    int n_segments;
    const struct dots_scribe_segment* segments; // ordered by start time; may overlap
    int n_windows;                              // 1 unless the audio exceeded 40 minutes
    bool truncated;                             // a pass hit its token limit before the answer was closed
    const char* json;                           // the model's own answer(s), one per line and window
};

struct dots_scribe_params dots_scribe_default_params(void);

// NULL if the file is not a dots_scribe GGUF or cannot be loaded.
struct dots_scribe_context* dots_scribe_init_from_file(const char* path, struct dots_scribe_params params);
void dots_scribe_free(struct dots_scribe_context* ctx);

// Output budget per pass. <= 0 restores the model's own: 22000 tokens up to 20
// minutes of audio, 44000 beyond.
void dots_scribe_set_max_new_tokens(struct dots_scribe_context* ctx, int n);

// Transcribe 16 kHz mono PCM. Audio over 40 minutes is split at quiet points
// into passes of at most 20 minutes; the model cannot carry a speaker across
// passes, so each pass numbers its speakers on from the previous one.
// NULL on failure. Free with dots_scribe_result_free().
struct dots_scribe_result* dots_scribe_transcribe(struct dots_scribe_context* ctx, const float* samples, int n_samples);
void dots_scribe_result_free(struct dots_scribe_result* result);

// ---- Stage helpers for the diff harness; free() what they return ----------

// Log-mel, (n_mels, T) row-major.
float* dots_scribe_compute_mel(struct dots_scribe_context* ctx, const float* samples, int n_samples, int* out_n_mels,
                               int* out_T);
// Projected audio embeddings, (N, dim) row-major.
float* dots_scribe_encode(struct dots_scribe_context* ctx, const float* mel, int n_mels, int T, int* out_N,
                          int* out_dim);
// The whole prompt for T mel frames, audio placeholders included.
int32_t* dots_scribe_prompt_ids(struct dots_scribe_context* ctx, int T, int* out_n);
// Next-token logits after the prompt, before grammar and loop suppression.
float* dots_scribe_prefill_logits(struct dots_scribe_context* ctx, const float* audio_embeds, int N, int dim, int T,
                                  int* out_vocab);

#ifdef __cplusplus
}
#endif
