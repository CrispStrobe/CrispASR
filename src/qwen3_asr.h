// qwen3_asr.h — public C API for Qwen/Qwen3-ASR-0.6B ggml runtime
//
// Multilingual speech recognition (30 languages) using a 2D-conv subsampler
// + 18-layer Whisper-style encoder + 28-layer Qwen3 0.6B LLM with audio-token
// injection. Models are loaded from GGUF files produced by:
//   `python models/convert-qwen3-asr-to-gguf.py --input <hf_dir> --output X.gguf`
//
// Reference: github.com/predict-woo/qwen3-asr.cpp (MIT) — used for
// architecture discovery only; no source vendored.

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct qwen3_asr_context;
struct ggml_tensor;

struct qwen3_asr_context_params {
    int n_threads;
    int verbosity;   // 0=silent 1=normal 2=verbose
    bool use_gpu;    // false => force CPU backend
    bool flash_attn; // true => use ggml_flash_attn_ext on the
                     // Whisper-style encoder + Qwen3 LLM SA blocks.
                     // Plumbed in PLAN #89 (May 2026); compute-graph
                     // wiring lands per backend in #86.
};

struct qwen3_asr_context_params qwen3_asr_context_default_params(void);

// Load model from GGUF.
struct qwen3_asr_context* qwen3_asr_init_from_file(const char* path_model, struct qwen3_asr_context_params params);

void qwen3_asr_free(struct qwen3_asr_context* ctx);

// Transcribe raw 16 kHz mono PCM. Returns malloc'd UTF-8 string (caller owns).
char* qwen3_asr_transcribe(struct qwen3_asr_context* ctx, const float* samples, int n_samples);

// ---- Stage-1 helpers exposed for differential testing ----------------------
//
// These let a test driver feed pre-computed mel features (matching the
// PyTorch reference processor) and pull intermediate activations back out,
// so we can diff against ground-truth .npy files dumped by
// models/qwen3-asr-reference-dump.py.

// Run the conv front-end only on a (n_mels, T_mel) mel spectrogram.
// Output is a malloc'd float buffer of shape (num_chunks, T_chunk_out, 896)
// in row-major order. *out_n_chunks / *out_T_chunk_out / *out_d filled in.
// Caller frees with free().
float* qwen3_asr_run_conv(struct qwen3_asr_context* ctx,
                          const float* mel_features, // F32, shape (n_mels, T_mel)
                          int n_mels, int T_mel, int* out_n_chunks, int* out_T_chunk_out, int* out_d);

// Run the full audio encoder (conv front-end + pos embed + 18 encoder layers
// + ln_post + proj1/GELU/proj2) on a (n_mels, T_mel) mel spectrogram.
// Output: malloc'd float buffer of shape (N_total, audio_proj_dim=1024) in
// row-major order. N_total = sum of valid post-CNN frames across all chunks.
// Caller frees with free().
float* qwen3_asr_run_encoder(struct qwen3_asr_context* ctx, const float* mel_features, int n_mels, int T_mel,
                             int* out_N_total, int* out_proj_dim);

// Run the Qwen3 0.6B LLM forward (text-only, no audio injection, no KV cache).
// Useful for differential testing the LLM forward in isolation against the
// HF reference. Returns malloc'd float buffer of shape (n_tokens, vocab_size)
// row-major. Caller frees with free().
float* qwen3_asr_run_llm(struct qwen3_asr_context* ctx, const int32_t* input_ids, int n_tokens, int* out_n_tokens,
                         int* out_vocab_size);

// Get the vocab string for a token ID. Returns "" if id is out of range.
// The string is in GPT-2 byte-encoded form (apply byte_decoder to recover
// raw UTF-8 bytes).
const char* qwen3_asr_token_text(struct qwen3_asr_context* ctx, int id);

// Tokenize a UTF-8 text string with the model's GPT-2 byte-level BPE.
// Handles Qwen3 special tokens (`<|im_start|>`, `<|audio_pad|>`, etc.) by
// looking them up in the vocab table directly before BPE-merging the
// surrounding plain text. Returns a malloc'd int32 array of token IDs;
// caller must free() the returned pointer. *out_n_tokens set on return.
int32_t* qwen3_asr_tokenize(struct qwen3_asr_context* ctx, const char* text, int* out_n_tokens);

// Compute the log-mel spectrogram for raw 16 kHz mono PCM samples, matching
// HuggingFace WhisperFeatureExtractor (n_fft=400, hop=160, 128 mel bins,
// log10 + clip-to-max-8 + (x+4)/4 normalization). Requires that the model
// GGUF includes audio.mel_filters + audio.mel_window (added by the latest
// converter). Returns a malloc'd float buffer of shape (n_mels=128, T_mel)
// row-major. *out_T_mel set on return. Caller frees with free().
float* qwen3_asr_compute_mel(struct qwen3_asr_context* ctx, const float* samples, int n_samples, int* out_n_mels,
                             int* out_T_mel);

// Look up token embeddings via the model's token_embd table. Returns a
// malloc'd float buffer of shape (n_tokens, d_model=1024) row-major. Caller
// frees with free().
float* qwen3_asr_embed_tokens(struct qwen3_asr_context* ctx, const int32_t* input_ids, int n_tokens);

// Run the Qwen3 0.6B LLM forward starting from precomputed inputs_embeds
// instead of input_ids. Used by the audio-injection path: caller computes
// text embeddings via qwen3_asr_embed_tokens(), splices in audio frames at
// the audio_pad positions, then calls this. Returns logits (n_tokens, vocab).
float* qwen3_asr_run_llm_from_embeds(struct qwen3_asr_context* ctx, const float* inputs_embeds, int n_tokens,
                                     int* out_n_tokens, int* out_vocab_size);

// ---- KV-cache LLM API (Stage 5) ---------------------------------------------
//
// Persistent K/V cache to enable O(N) per-step incremental decoding instead
// of O(N) full forwards. Use case:
//
//   qwen3_asr_kv_init(ctx, max_ctx);     // once per session, allocates cache
//   qwen3_asr_kv_reset(ctx);             // start of each utterance
//   logits = qwen3_asr_run_llm_kv(ctx, prompt_embeds, T_prompt, 0);
//   // logits[(T_prompt-1)*vocab .. ] = next-token logits
//   while (...) {
//     embed_one_token(...);
//     logits = qwen3_asr_run_llm_kv(ctx, &one_embed, 1, n_used);
//     // n_used auto-advances by ctx after each call
//   }
//
// `n_past` is the number of tokens already in the cache. The graph writes
// the new tokens at positions [n_past, n_past+n_tokens) and reads keys/values
// from positions [0, n_past+n_tokens) for attention. The cache is held in a
// dedicated backend buffer of shape (head_dim, max_ctx, n_kv_heads, n_layers)
// for both K and V.
//
// The normal path returns only the final row (1, vocab). Caller frees with free().

// Allocate the KV cache. Call once per context, before the first kv call.
bool qwen3_asr_kv_init(struct qwen3_asr_context* ctx, int max_ctx);

// Grow the cache to at least max_ctx positions and keep what it holds, so a
// long decode can start small instead of allocating its worst case up front
// (qwen3_asr_kv_init discards the contents when it grows). On failure the old
// cache stays valid and false is returned.
bool qwen3_asr_kv_grow(struct qwen3_asr_context* ctx, int max_ctx);

// Reset the cache pointer to 0 (does NOT zero memory). Call at the start of
// each new utterance.
void qwen3_asr_kv_reset(struct qwen3_asr_context* ctx);
// The tensors of the KV cache, of the shape (head_dim, positions, heads, layers): stores up to `cap` of them in `out` and
// returns how many there are. For core_kv_slots::keep_words(); valid until the cache is created anew.
int qwen3_asr_kv_tensors(struct qwen3_asr_context* ctx, struct ggml_tensor** out, int cap);

// Run the LLM forward writing into the persistent KV cache.
float* qwen3_asr_run_llm_kv(struct qwen3_asr_context* ctx, const float* inputs_embeds, int n_tokens, int n_past,
                            int* out_n_tokens, int* out_vocab_size);

// Most input tokens of one qwen3_asr_run_llm_kv_all / _rows call; more return nullptr.
#define QWEN3_ASR_KV_ROWS_MAX 32

// As qwen3_asr_run_llm_kv, but returns the logits after every one of the
// n_tokens inputs, (n_tokens, vocab) row-major: the verify pass of drafted
// tokens. To drop rejected ones, continue with a smaller n_past.
float* qwen3_asr_run_llm_kv_all(struct qwen3_asr_context* ctx, const float* inputs_embeds, int n_tokens, int n_past,
                                int* out_vocab_size);

// Qualification-only causal verifier: returns all input rows (1..32).
// Same KV write/overwrite contract as run_llm_kv; normal callers keep its
// last-row-only optimization. Caller frees returned logits.
float* qwen3_asr_run_llm_kv_rows(struct qwen3_asr_context* ctx, const float* inputs_embeds, int n_tokens, int n_past,
                                 int* out_n_tokens, int* out_vocab_size);

// ---- Forced-alignment API (Qwen3-ForcedAligner-0.6B) ----------------------
//
// The Qwen3-ForcedAligner-0.6B variant has the same architecture as
// Qwen3-ASR-0.6B (audio encoder + 28-layer Qwen3 LLM body) but its lm_head
// outputs 5000 timestamp classes instead of the 152064 token vocab. Each
// `<|timestamp|>` placeholder (token id 151705) the caller embeds in the
// input gets a 5000-way softmax prediction; argmax * 80 ms = the timestamp
// at that position.
//
// Use it for forced alignment by:
//   1. Tokenizing the prompt with `<|timestamp|>` placeholders between
//      each word (or character for CJK languages).
//   2. Calling qwen3_asr_embed_tokens() + splicing audio embeds into
//      `<|audio_pad|>` slots, same as the regular ASR path.
//   3. Calling qwen3_asr_run_aligner() — ONE forward pass over the whole
//      prompt, no autoregressive decoding. Returns the full
//      (n_tokens, lm_head_dim) logits buffer so the caller can read out
//      the timestamp class at each placeholder position.
//
// Use qwen3_asr_lm_head_dim() to find out whether a loaded model is the
// FA variant (== 5000) or the regular ASR variant (== 152064 / 151936).

// Returns the loaded model's lm_head output dimension. For Qwen3-ASR-*B
// this equals the token vocab size (151936 / 152064). For
// Qwen3-ForcedAligner-0.6B this is 5000 (timestamp classes).
int qwen3_asr_lm_head_dim(struct qwen3_asr_context* ctx);

// #455 Raon-Speech-9B (GGUF qwen3asr.variant = "raon-speech"). The audio
// path differs from Qwen3-ASR: 8 s chunks at 24 kHz, per-chunk mel, a
// 12.5 Hz frame grid and an EmbeddingAdaptor to the LLM width. Use
// qwen3_asr_raon_encode instead of compute_mel + run_encoder; it returns
// LLM-ready embeddings (out_N rows of out_dim). The _stages variant also
// returns one chunk's mel (mel_chunk; -1 = the last; n_mels x T, mel-major)
// and the pre-adaptor encoder frames (out_N x enc_dim) for the diff harness;
// free() them.
bool qwen3_asr_is_raon_speech(struct qwen3_asr_context* ctx);
// #602 Rumble-2-Flash: control-token prefix for the system turn ("" if none).
const char* qwen3_asr_system_prefix(struct qwen3_asr_context* ctx);
float* qwen3_asr_raon_encode(struct qwen3_asr_context* ctx, const float* samples, int n_samples, int* out_N,
                             int* out_dim);
float* qwen3_asr_raon_encode_stages(struct qwen3_asr_context* ctx, const float* samples, int n_samples, int mel_chunk,
                                    float** out_mel, int* out_T, float** out_enc, int* out_enc_dim, int* out_N,
                                    int* out_dim);

// Run a single full-T forward pass through the LLM body (NOT autoregressive,
// no KV cache) starting from already-embedded inputs. Returns the lm_head
// logits at every position (not just last-token), shape
// (lm_head_dim, n_tokens) row-major. *out_lm_head_dim and *out_n_tokens
// filled in. Caller frees the returned buffer with free().
float* qwen3_asr_run_aligner(struct qwen3_asr_context* ctx, const float* inputs_embeds, int n_tokens, int* out_n_tokens,
                             int* out_lm_head_dim);

// High-level forced-alignment entry point. Runs the whole pipeline:
//   1. compute mel from raw 16 kHz mono PCM
//   2. run audio encoder to get audio_embeds
//   3. build the prompt: <|audio_start|> <|audio_pad|>×N <|audio_end|>
//      word_1 <timestamp><timestamp> word_2 <timestamp><timestamp>
//      ... word_M <timestamp><timestamp>
//      Each word's two `<timestamp>` placeholders predict the start/end
//      class respectively.
//   4. embed the prompt token IDs and splice audio_embeds into the
//      audio_pad slots
//   5. run the FA forward (single pass via qwen3_asr_run_aligner)
//   6. argmax over the 5000 lm_head_dim outputs at each <timestamp>
//      position, multiply by `timestamp_segment_time_ms` (default 80 ms)
//      to get ms.
//
// Outputs: parallel arrays `out_start_ms[M]` and `out_end_ms[M]` with
// the per-word timestamps in milliseconds. The caller must allocate
// these arrays with at least `n_words` int64_t entries each. Returns
// 0 on success, non-zero on failure.
int qwen3_asr_align_words(struct qwen3_asr_context* ctx, const float* samples, int n_samples, const char** words,
                          int n_words, int64_t* out_start_ms, int64_t* out_end_ms);

// Diagnostic/porting API: additionally copy the final normalized hidden state
// at each timestamp marker into `out_hidden`, in word/start/end order. The
// buffer capacity is measured in float elements and must hold 2*n_words*d_model.
// This opt-in path leaves the existing alignment API and its graph unchanged.
int qwen3_asr_align_words_with_hidden(struct qwen3_asr_context* ctx, const float* samples, int n_samples,
                                      const char** words, int n_words, int64_t* out_start_ms, int64_t* out_end_ms,
                                      float* out_hidden, size_t hidden_capacity);

// Experimental isolated Ultra base+local-head path. The caller supplies the
// separately converted F32 head sidecar and output arrays of n_words doubles;
// times are milliseconds. The normal aligner is unchanged. This is not yet
// wired into CLI, the session C ABI, or language bindings.
int qwen3_asr_align_words_ultra(struct qwen3_asr_context* ctx, const float* samples, int n_samples, const char** words,
                                int n_words, const char* head_gguf, double* out_start_ms, double* out_end_ms);


#ifdef __cplusplus
}
#endif
