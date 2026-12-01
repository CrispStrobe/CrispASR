// gigaam.h — public C API for the ai-sage/GigaAM-v3, GigaAM-v4 and
// GigaAM-Multilingual-v2 ggml runtime
//
// GigaAM-v3: Russian ASR. A 16-layer rotary Conformer encoder (220 M params)
// with either a CTC head or an RNN-Transducer head, in four shipped flavours:
//
//   gigaam-v3-ctc        charwise vocab (33 Cyrillic chars), lowercase, no
//                        punctuation
//   gigaam-v3-rnnt       same vocab, transducer decode (lower WER)
//   gigaam-v3-e2e-ctc    SentencePiece 256, punctuation + inverse text
//                        normalization baked into the vocabulary
//   gigaam-v3-e2e-rnnt   SentencePiece 1024, punctuation + ITN, best WER
//
// GigaAM-v4: Russian + English ASR. A Zapformer encoder (three stacks, the
// middle one at half the frame rate) with the same two head kinds. The HF
// checkpoints carry two heads each — `e2e` (punctuation + casing + ITN) and
// `raw` (lowercase, unpunctuated) — and the converter writes one per GGUF:
//
//   gigaam-v4-e2e-rnnt   SentencePiece 1024 per head
//   gigaam-v4-raw-rnnt
//   gigaam-v4-e2e-ctc    charwise, 145 / 60 characters
//   gigaam-v4-raw-ctc
//
// GigaAM-Multilingual-v2: the same Zapformer family, larger, with a language
// input — 21 languages, RNN-T heads only:
//
//   gigaam-multilingual-v2-e2e-rnnt   SentencePiece, 4026 pieces
//   gigaam-multilingual-v2-raw-rnnt   SentencePiece, 2026 pieces
//
// A single GGUF carries the encoder kind (`gigaam.encoder_type`, absent =
// v3 Conformer), the head type (`gigaam.head_type`), the tokenizer kind
// (`gigaam.tokenizer_type`) and, for Multilingual-v2, its languages
// (`gigaam.lang.codes`), so one runtime serves all of them.
//
// Models come from GGUF files produced by:
//   python models/convert-gigaam-to-gguf.py --model <dir|repo> --revision <rev>
//          --output X.gguf                                       (v3)
//   python models/convert-gigaam-v4-to-gguf.py --model <dir|repo> --revision <rnnt|ctc>
//          --head <e2e|raw> --output X.gguf                      (v4, Multilingual-v2)

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct gigaam_context;

struct gigaam_context_params {
    int n_threads;
    bool use_flash; // flash attention in the encoder (default: false)
    int verbosity;  // 0=silent 1=normal 2=verbose
    bool use_gpu;   // false => force CPU backend
};

struct gigaam_context_params gigaam_context_default_params(void);

struct gigaam_context* gigaam_init_from_file(const char* path_model, struct gigaam_context_params params);

void gigaam_free(struct gigaam_context* ctx);

// ---- Per-token / per-word data returned by gigaam_transcribe_ex() ----

struct gigaam_token_data {
    int id;        // vocabulary id
    char text[48]; // decoded text (SentencePiece '▁' converted to ' ')
    int64_t t0;    // start time, centiseconds (absolute, includes t_offset_cs)
    int64_t t1;    // end time, centiseconds
    float p;       // softmax probability of the emitted token [0,1]
};

struct gigaam_word_data {
    char text[64]; // word text (no leading space)
    int64_t t0;
    int64_t t1;
    float p; // mean probability across the word's sub-word tokens
};

struct gigaam_result {
    char* text; // full transcript (malloc'd, caller owns)
    struct gigaam_token_data* tokens;
    int n_tokens;
    struct gigaam_word_data* words;
    int n_words;
};

void gigaam_result_free(struct gigaam_result* r);

// Transcribe raw 16 kHz mono PCM, returning a malloc'd UTF-8 string.
char* gigaam_transcribe(struct gigaam_context* ctx, const float* samples, int n_samples);

// Like gigaam_transcribe but returns per-token timings. Timestamps are one
// encoder frame (40 ms) wide and come from the frame at which the token was
// emitted — for CTC heads that is the argmax frame, for RNN-T the frame the
// transducer emitted on.
//
// t_offset_cs: absolute start of this audio slice in centiseconds (pass
// vad_segment_t0_seconds * 100 when slicing long audio).
struct gigaam_result* gigaam_transcribe_ex(struct gigaam_context* ctx, const float* samples, int n_samples,
                                           int64_t t_offset_cs);

// ---- Model introspection ----

int gigaam_n_vocab(struct gigaam_context* ctx);
int gigaam_blank_id(struct gigaam_context* ctx);
const char* gigaam_token_to_str(struct gigaam_context* ctx, int token_id);
int gigaam_frame_dur_cs(struct gigaam_context* ctx); // centiseconds per encoder frame
int gigaam_n_mels(struct gigaam_context* ctx);
int gigaam_sample_rate(struct gigaam_context* ctx);
int gigaam_d_model(struct gigaam_context* ctx);
// v3: Conformer layers. v4: Zapformer stacks — the granularity of
// gigaam_run_encoder_dump().
int gigaam_n_layers(struct gigaam_context* ctx);
// 1 iff this GGUF carries an RNN-T head (0 = CTC head).
int gigaam_is_rnnt(struct gigaam_context* ctx);
// 1 iff the tokenizer is SentencePiece (0 = charwise). SentencePiece models
// are the `e2e_*` ones and emit punctuation + capitalisation.
int gigaam_is_spm(struct gigaam_context* ctx);
// 1 iff the encoder is the Zapformer of GigaAM-v4 / Multilingual-v2 (0 = the
// v3 Conformer).
int gigaam_is_zapformer(struct gigaam_context* ctx);
// Approximate encoder frame count for n_samples (for memory policy).
int gigaam_est_enc_frames(struct gigaam_context* ctx, int n_samples);

// Max symbols the RNN-T greedy decoder may emit per encoder frame.
// Matches RNNTGreedyDecoding(max_symbols_per_step): 10 for v3 / v4, 3 for
// Multilingual-v2. <= 0 restores the model's value. No effect on CTC heads.
void gigaam_set_max_symbols(struct gigaam_context* ctx, int max_symbols);

// ---- Language hint (GigaAM-Multilingual-v2) ----
//
// Multilingual-v2 conditions its encoder on a language hint:
//   "auto"           the model's own "auto" slot (the default)
//   "ru", "de", ...  one of the checkpoint's languages
//   "ru-en"          a mixture: the named languages weighted equally
// Parts are case-insensitive; "kz" is an alias of "kk". A part after the
// first that is not a language of the checkpoint but looks like a region
// subtag (two letters or three digits) is ignored, so "en-US" means "en" and
// "pt-BR" means "pt". v3 and v4 have no language input.

// Number of languages the model is conditioned on (21 for Multilingual-v2),
// 0 for a model without a language input (v3, v4).
int gigaam_n_languages(struct gigaam_context* ctx);
// Code of language i, 0 <= i < gigaam_n_languages(); NULL otherwise.
const char* gigaam_language_code(struct gigaam_context* ctx, int i);
// The current hint ("auto" after init), or NULL for a model without a
// language input.
const char* gigaam_get_language(struct gigaam_context* ctx);
// Sets the hint for the following transcriptions. NULL or "" = "auto".
// Returns 0 on success, -1 when a part names no language of this model
// (the message goes to stderr and the previous hint stays). On v3 / v4 the
// hint is ignored and 0 is returned.
int gigaam_set_language(struct gigaam_context* ctx, const char* language);
// Checks a hint against a GGUF without loading it (metadata only): 1 = the
// model has a language input and the hint is valid for it, 0 = it has one and
// the hint is not valid, -1 = no language input (v3, v4) or unreadable file.
int gigaam_check_language_file(const char* path, const char* language);

// ---- Stage-level entry points (for crispasr-diff) ----
// Each returns a malloc'd F32 buffer the caller must free(), or nullptr.

// Log-mel spectrogram of raw 16 kHz mono PCM.
// Output layout: row-major (n_mels, T_mel) — each mel band's time series is
// contiguous, which is what the conv1d subsampling consumes.
float* gigaam_compute_mel(struct gigaam_context* ctx, const float* samples, int n_samples, int* out_n_mels,
                          int* out_T_mel);

// Run the encoder on a mel spectrogram (layout as produced above).
// Output layout: row-major (T_enc, d_model).
float* gigaam_run_encoder(struct gigaam_context* ctx, const float* mel, int n_mels, int T_mel, int* out_T_enc,
                          int* out_d_model);

// Run the encoder and capture per-stage intermediates.
//   out[0]    : after pre-encode (v3: conv1d subsampling; v4: the Conv2d
//               frontend + its output projection)
//   out[1..N] : after each conformer layer (v3) or Zapformer stack (v4),
//               N = gigaam_n_layers()
// Each buffer must hold T_enc * d_model floats; use gigaam_est_enc_frames()
// to size them. Returns 0 on success.
int gigaam_run_encoder_dump(struct gigaam_context* ctx, const float* mel, int n_mels, int T_mel, float** out,
                            int out_count, int* out_T_enc, int* out_d_model);

// CTC heads only: log-softmax'd head output, row-major (T_enc, num_classes).
float* gigaam_ctc_log_probs(struct gigaam_context* ctx, const float* enc_frames, int T_enc, int d_model,
                            int* out_n_classes);

// RNN-T heads only.
// joint.enc projection of every encoder frame — row-major (T_enc, joint_hidden).
float* gigaam_joint_project_encoder(struct gigaam_context* ctx, const float* enc_frames, int T_enc, int d_model,
                                    int* out_joint_hidden);
// Predictor output for the zero embedding + zero state (the t=0 entry point,
// i.e. RNNTDecoder.predict(None, None)). Length pred_hidden.
float* gigaam_predictor_initial(struct gigaam_context* ctx, int* out_pred_hidden);
// One joint step: RAW logits (no log_softmax), length num_classes.
float* gigaam_joint_step(struct gigaam_context* ctx, const float* proj_enc, const float* pred_out,
                         int* out_num_classes);

#ifdef __cplusplus
}
#endif
