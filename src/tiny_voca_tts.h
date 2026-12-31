// tiny_voca_tts.h — Tiny-Voca v2 TTS native CPU runtime (Arabic + English
// code-switching; oddadmix/tiny-voca-arabic-code-switching, Apache-2.0).
//
// NOT VITS: a feed-forward transformer (rotary attention, depthwise conv,
// GELU FFN) predicts durations, F0/voicing/energy and filter cepstra, and a
// pitch-driven source-filter head synthesizes the 24 kHz waveform from a
// band-limited harmonic pulse train plus gaussian noise, each shaped in the
// STFT domain by time-varying complex-cepstrum filters. 4.54M params.
//
// Text front end: Arabic MSA rules (letter -> phoneme, article assimilation,
// hamzat al-wasl, stress by syllable weight) on vowelled text, vowelized by a
// CATT-derived word glossary baked into the GGUF (approximates the neural CATT
// diacritizer of the reference pipeline, see docs/tts.md); English via the
// bundled CMUdict-derived lexicon. 86-symbol IPA inventory shared by both.
//
// Voices: arcs_male (0), arcs_female (1). Output 24 kHz mono float32.

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct tiny_voca_context;

struct tiny_voca_params {
    int n_threads;
    int verbosity;     // 0=silent, 1=normal, 2=verbose
    bool use_gpu;      // reserved: the runtime is CPU-only (documented in docs/tts.md)
    float speed;       // 1.0 = as predicted; 0.25..4.0 (time-scale via durations)
    float pitch_shift; // added to log F0 (0.058 is about one semitone)
    float pitch_range; // scales pitch movement around the utterance mean (1.0 = as predicted)
    uint32_t seed;     // 0 = fixed default seed 0 (deterministic noise stream like the reference)
    int speaker_id;    // 0 = arcs_male, 1 = arcs_female
    int max_tokens;    // 0 = model default (512); sentences longer are split at commas
};

struct tiny_voca_params tiny_voca_default_params(void);

struct tiny_voca_context* tiny_voca_init_from_file(const char* path_model, struct tiny_voca_params params);
void tiny_voca_free(struct tiny_voca_context* ctx);

// Text of any length -> mono PCM at the model sample rate (24 kHz).
// Sentences are split and joined like upstream speak_text(); a sentence too
// long for one model call is cut at commas, then between words. The joined
// waveform is scaled down as a whole when its peak exceeds 0.99.
// *pcm_out is malloc'd float32 (free with free()); returns the sample count,
// or -1 when the text has nothing to pronounce / synthesis fails.
int tiny_voca_synthesize(struct tiny_voca_context* ctx, const char* text, float** pcm_out, int* sample_rate_out);

// One utterance from explicit token ids and stress values (ids < n_vocab,
// stress 0/1/2), bypassing the text front end. Used by the parity harness and
// tests; -1 on error.
int tiny_voca_synthesize_ids(struct tiny_voca_context* ctx, const int32_t* ids, const int32_t* stress, int n_tokens,
                             float** pcm_out, int* sample_rate_out);

// Text front end only: the reference-compatible token stream for `text`.
// Returns the token count, or -1 when the text has nothing to pronounce.
// ids/stress/symbols are caller buffers of `capacity`; *n_out is set to the
// number of tokens produced (ids and stress are filled whether or not the
// caller had room; symbols (UTF-8 strings, may be NULL) only when they fit).
int tiny_voca_phonemize(struct tiny_voca_context* ctx, const char* text, int32_t* ids, int32_t* stress,
                        const char** symbols, int capacity, int* n_out);

// Voice (speaker) selection.
int tiny_voca_n_speakers(const struct tiny_voca_context* ctx);
const char* tiny_voca_speaker_name(const struct tiny_voca_context* ctx, int speaker_id);
int tiny_voca_set_speaker_id(struct tiny_voca_context* ctx, int speaker_id);
// 0 on success, -1 invalid argument, -2 no such voice.
int tiny_voca_set_speaker_by_name(struct tiny_voca_context* ctx, const char* name);

// Runtime parameters.
void tiny_voca_set_speed(struct tiny_voca_context* ctx, float speed);
void tiny_voca_set_pitch_shift(struct tiny_voca_context* ctx, float pitch_shift);
void tiny_voca_set_pitch_range(struct tiny_voca_context* ctx, float pitch_range);
void tiny_voca_set_seed(struct tiny_voca_context* ctx, uint32_t seed);
void tiny_voca_set_max_tokens(struct tiny_voca_context* ctx, int max_tokens);

int tiny_voca_sample_rate(const struct tiny_voca_context* ctx);
int tiny_voca_n_vocab(const struct tiny_voca_context* ctx);

#ifdef __cplusplus
}
#endif
