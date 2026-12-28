// omniasr.h — Facebook OmniASR (wav2vec2 encoder + CTC or LLM decoder).
//
// Two model types (auto-detected from GGUF metadata):
//   * CTC: encoder + linear CTC head (non-autoregressive, fastest)
//   * LLM: encoder + 12-layer LLaMA decoder (autoregressive, best quality)
//
// Input: raw 16kHz mono PCM. Output: text via SentencePiece tokenizer.
// 300M–7B params, 1600+ languages, Apache-2.0.

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct omniasr_context;

struct omniasr_context_params {
    int n_threads;
    int max_new_tokens;   // LLM decoder generation cap
    int verbosity;        // 0=silent 1=normal 2=verbose
    const char* language; // omniasr_set_language, NULL for none
    bool use_gpu;         // false => force CPU backend
    float temperature;    // 0 = greedy argmax, >0 = softmax sampling
    int beam_size;        // 1 = greedy/sampled (default); >1 = deterministic beam search (LLM variant only)
};

struct omniasr_context_params omniasr_context_default_params(void);

struct omniasr_context* omniasr_init_from_file(const char* path_model, struct omniasr_context_params params);

void omniasr_free(struct omniasr_context* ctx);

// Transcribe raw 16 kHz mono PCM audio.
// Returns malloc'd UTF-8 string, caller frees with free().
char* omniasr_transcribe(struct omniasr_context* ctx, const float* samples, int n_samples);

// Like omniasr_transcribe, but for the CTC model_type also hands back the raw
// per-frame logits from the CTC head. On return, if out_logits != NULL and the
// model is CTC, *out_logits is a malloc'd [n_vocab * n_frames] buffer
// (frame-major: logits[t*n_vocab + v], pre-softmax) that the caller frees with
// free(); *out_n_vocab / *out_n_frames give the shape. For the LLM model_type
// (no dense grid) the out params are left 0/NULL and this behaves exactly like
// omniasr_transcribe. Text return + free contract identical to omniasr_transcribe.
char* omniasr_transcribe_with_logits(struct omniasr_context* ctx, const float* samples, int n_samples,
                                     float** out_logits, int* out_n_vocab, int* out_n_frames);

// The language as "de", "deu" or "deu_Latn", see core/omniasr_langs.h. LLM models are told it. CTC models choose one script
// for a text, see core/ctc_script.h, and the language helps when the audio leaves it open. NULL, "auto" or an unknown
// code: the audio decides alone. The language of the parameters is the default.
void omniasr_set_language(struct omniasr_context* ctx, const char* language);

// CTC models read a recording longer than this in overlapping windows, whose logits are joined before they are decoded.
// Default 7 seconds, 0 = never split.
void omniasr_set_ctc_window(struct omniasr_context* ctx, float seconds);

// Greedy CTC decode of a frame-major logit grid as returned by
// omniasr_transcribe_with_logits (logits[t*n_vocab + v]) — lets a caller stitch
// the grids of overlapping chunks and decode once. CTC models only; returns a
// malloc'd string (free()) or NULL when empty / not CTC.
char* omniasr_ctc_decode_logits(struct omniasr_context* ctx, const float* logits, int n_vocab, int n_frames);

// Variant for the LLM model variant: returns text plus per-token ids and
// softmax probabilities (CPU-side argmax + softmax). Returns nullptr for the
// CTC variant — use omniasr_transcribe instead. Free with omniasr_result_free.
struct omniasr_result {
    char* text;
    int* token_ids;
    float* token_probs;
    int n_tokens;
};

struct omniasr_result* omniasr_transcribe_with_probs(struct omniasr_context* ctx, const float* samples, int n_samples);

void omniasr_result_free(struct omniasr_result* r);

// Token text lookup (id → vocab piece, no detokenisation).
const char* omniasr_token_text(struct omniasr_context* ctx, int id);

// Number of entries in the loaded model's vocabulary (0 if none). Pairs with
// omniasr_token_text to enumerate the SentencePiece pieces for CTC
// detokenisation (id range [0, omniasr_n_vocab)).
int omniasr_n_vocab(struct omniasr_context* ctx);

// Sticky per-call seed for the multinomial sampler. 0 (default) = derive
// deterministically from the encoder output. Non-zero values let
// best-of-N callers draw independent samples from the same audio.
void omniasr_set_seed(struct omniasr_context* ctx, uint64_t seed);

// Sticky beam size for the LLM decoder. 1 = greedy/sampled (default).
// >1 = deterministic beam search via per-beam KV snapshot/restore.
// Mutually exclusive with temperature sampling — beam path always picks
// by cumulative log-prob. CTC variant ignores this.
void omniasr_set_beam_size(struct omniasr_context* ctx, int beam_size);

// Returns true if the loaded model is a CTC variant (not LLM).
bool omniasr_is_ctc(struct omniasr_context* ctx);

#ifdef __cplusplus
}
#endif
