// euphon_vadr.h — Euphon VAD-R (tetiai/euphon-vad-r), voice activity only.
//
// A causal transformer over 20 ms frames: attention over the last 5 s plus slow
// moving averages (2, 10 and 60 s), no look-ahead. The published model also
// predicts turn-taking and reads a second channel, what a voice agent is
// playing. Here that channel is silent and only the speech probability is
// computed. Reads the GGUF files of tetiai/euphon-vad-r-GGUF as published.
//
// The model is read-only and can serve any number of streams at the same time.
// A stream must not be used from two threads at once.

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#define EUPHON_VADR_SAMPLE_RATE 16000
#define EUPHON_VADR_HOP 320 // samples per frame, 20 ms

struct euphon_vadr_model;
struct euphon_vadr_stream;

// Returns NULL, with a message on stderr, if the file is not a usable model.
struct euphon_vadr_model* euphon_vadr_init(const char* model_path);
void euphon_vadr_free(struct euphon_vadr_model* model); // after all its streams

struct euphon_vadr_stream* euphon_vadr_stream_new(const struct euphon_vadr_model* model);
void euphon_vadr_stream_free(struct euphon_vadr_stream* stream);
void euphon_vadr_stream_reset(struct euphon_vadr_stream* stream);

// Scores the next n_frames * EUPHON_VADR_HOP samples (16 kHz mono) and writes one
// speech probability per frame. The state carries over, so how a recording is
// cut into calls does not matter. Returns 0, or non-zero if the computation
// failed; the stream is then reset.
int euphon_vadr_stream_push(struct euphon_vadr_stream* stream, const float* samples, int n_frames, int n_threads,
                            float* probs);

#ifdef __cplusplus
}
#endif
