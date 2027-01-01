// MT-Sidon (SaruLab): separate a conversation into one restored 24 kHz track
// per speaker (#675). Blueprint: github.com/sarulab-speech/Sidon (MIT), module
// sidon.mtsidon; weights huggingface.co/sarulab-speech/MT-Sidon (CC-BY-NC-4.0).
//
// NVIDIA's Nemotron-3-Diarization (its own GGUF, src/nemotron3_diar.h) says who
// speaks when. For every speaker one pass of a w2v-BERT encoder, conditioned on
// that speaker's activity and everybody else's, predicts SSL-VAE latents, and a
// DAC decoder renders them. The graphs live in src/sidon.cpp, the selection and
// windowing rules in src/core/mt_sidon_plan.h.
//
// Up to 120 s run in one pass, as upstream evaluated the model. Longer input,
// and input beyond the single-pass memory cap (CRISPASR_SIDON_MEM_BUDGET_MB),
// runs in 30 s windows joined per speaker, upstream's separate_recording.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

struct mt_sidon_context;

struct mt_sidon_params {
    int n_threads; // <= 0: runtime default
    bool use_gpu;  // prefer a GPU; unsupported ops fall back to the CPU
    int gpu_device;
    int verbosity;
    // Nemotron-3-Diarization GGUF. NULL/empty: $CRISPASR_MTSIDON_DIARIZER, else
    // Nemotron-3-Diarization.q8_0.gguf next to the model.
    const char* diarizer_path;
    // Opt-in (equal to the old Python Sidon serial_speakers=false): restore all
    // speakers of a pass in one batched predictor graph instead of one pass per
    // speaker. Faster on multi-speaker audio, uses K x activation VRAM.
    bool batch_speakers;
    // Opt-in (upstream Sidon PR #26 / --match-input-level): scale all restored
    // tracks of a recording by one shared gain so, summed, they have the raw
    // input mixture's RMS level. Relative speaker balance is preserved.
    bool match_input_level;
    // Default on (upstream Sidon PR #27 / --no-refresh-cache): for recordings
    // longer than 120 s, use the refreshed streaming speaker-cache ranking.
    // false restores the previous selection rule.
    bool refresh_cache;
};

struct mt_sidon_result {
    int n_sources;  // speakers found, in order of arrival; 0 when nobody speaks
    int n_channels; // 1
    int n_samples;  // at sample_rate
    int sample_rate;
    float** sources;
    const char** source_names; // "speaker1", "speaker2", ...
};

struct mt_sidon_params mt_sidon_default_params(void);
struct mt_sidon_context* mt_sidon_init_from_file(const char* path, struct mt_sidon_params params);
void mt_sidon_free(struct mt_sidon_context* ctx);

// `n_samples` frames of interleaved `in_channels` audio at 24 kHz (averaged to
// mono). n_speakers > 0 restores that many of the most active speakers; <= 0
// restores everyone with more than one second of speech, at most four.
// NULL on failure.
struct mt_sidon_result* mt_sidon_separate(struct mt_sidon_context* ctx, const float* pcm, int n_samples,
                                          int in_channels, int n_speakers);
void mt_sidon_result_free(struct mt_sidon_result* result);

int mt_sidon_sample_rate(const struct mt_sidon_context* ctx); // 24000
int mt_sidon_max_speakers(const struct mt_sidon_context* ctx);
const char* mt_sidon_source_name(int idx); // NULL when out of range

// Stage diff against a tools/reference_backends/mt_sidon.py archive. Every stage
// is fed the reference's own input, then the chain runs end to end. Returns 0
// when every teacher-forced stage passes its gate.
int mt_sidon_diff(const char* model_gguf, const char* ref_gguf, int verbosity);

#ifdef __cplusplus
}
#endif
