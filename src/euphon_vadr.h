// euphon_vadr.h — Euphon VAD-R (tetiai/euphon-vad-r): voice activity and turn-taking.
//
// A causal transformer over 20 ms frames: attention over the last 5 s plus slow
// moving averages (2, 10 and 60 s), no look-ahead. It hears the user and, in a
// voice agent, what the agent is playing. Reads the GGUF files of
// tetiai/euphon-vad-r-GGUF as published. The rules that turn the outputs into
// events are in euphon_turns.h.
//
// The model is read-only and can serve any number of streams at the same time.
// A stream must not be used from two threads at once.

#pragma once

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EUPHON_VADR_SAMPLE_RATE 16000
#define EUPHON_VADR_HOP 320 // samples per frame, 20 ms

struct euphon_vadr_model;
struct euphon_vadr_stream;

// Outputs for one frame, as probabilities.
struct euphon_vadr_frame {
    float vad;         // the user is speaking
    float eot;         // the user has finished their turn
    float backchannel; // a short reaction of the agent ("mm-hm") would fit
    float barge_in;    // speech over the agent is an interruption, not a short response
    float user_laugh, raised_voice, whisper, filled_pause;
};

// Decision thresholds that the authors calibrated and stored in the file.
struct euphon_vadr_thresholds {
    float eot_threshold, eot_min_silence_ms, barge_threshold, bc_threshold;
};

// Whether this is a GGUF file of this architecture. Silent if there is no such file.
bool euphon_vadr_is_model_file(const char* path);

// Returns NULL, with a message on stderr, if the file is not a usable model.
struct euphon_vadr_model* euphon_vadr_init(const char* model_path);
void euphon_vadr_free(struct euphon_vadr_model* model); // after all its streams
struct euphon_vadr_thresholds euphon_vadr_get_thresholds(const struct euphon_vadr_model* model);

// with_agent = 0: the agent is silent for the whole stream, which takes less time.
struct euphon_vadr_stream* euphon_vadr_stream_new(const struct euphon_vadr_model* model, int with_agent);
void euphon_vadr_stream_free(struct euphon_vadr_stream* stream);
void euphon_vadr_stream_reset(struct euphon_vadr_stream* stream);

// Scores the next n_frames * EUPHON_VADR_HOP samples (16 kHz mono) and writes one
// result per frame. `agent` has as many samples, or is NULL while the agent is
// silent; it is ignored in a stream made without agent. The state carries over,
// so how a recording is cut into calls does not matter. Returns 0, or non-zero if
// the computation failed; the stream is then reset.
int euphon_vadr_stream_push(struct euphon_vadr_stream* stream, const float* user, const float* agent, int n_frames,
                            int n_threads, struct euphon_vadr_frame* out);

#ifdef __cplusplus
}
#endif
