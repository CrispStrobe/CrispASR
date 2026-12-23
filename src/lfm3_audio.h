// src/lfm3_audio.h — public C API for the LiquidAI LFM3-Audio ggml runtime (#743)
//
// Speech in, text out (ASR / speech translation / audio Q&A):
//   log-mel (128, 25 ms Hann / 10 ms hop, log10, (x+4)/4)
//   → 3× stride-2 Conv2d downsampler (8 mel frames → 1 token)
//   → 17-layer LFM2 hybrid encoder (short-conv + causal sliding-window-32 GQA)
//   → LayerNorm/GELU projector
//   → 24-layer LFM3 backbone (short-conv K=7, full + sliding-256 GQA with
//     QK-RMSNorm, zero-tail partial RoPE, per-head sigmoid output gate,
//     sandwich norms) → tied lm_head, greedy decode.
// Speech output (LiquidCodec + MaskGIT depth decoder) is not implemented yet.
//
// GGUF produced by:
//   python models/convert-lfm3-audio-to-gguf.py --model LiquidAI/LFM3-Audio-2B --output lfm3-audio-2b-f16.gguf
//
// License of the weights: LFM Open License v1.0 (commercial use only below
// US$10M annual revenue).

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct lfm3_audio_context;

struct lfm3_audio_context_params {
    int n_threads;
    int verbosity; // 0=silent 1=normal 2=verbose
    bool use_gpu;
};

struct lfm3_audio_context_params lfm3_audio_context_default_params(void);

struct lfm3_audio_context* lfm3_audio_init_from_file(const char* path_model, struct lfm3_audio_context_params params);
void lfm3_audio_free(struct lfm3_audio_context* ctx);

// Transcribe raw 16 kHz mono PCM. Returns a malloc'd UTF-8 string the caller
// must free(), or NULL on failure.
// system_prompt: full system prompt, e.g. "Perform ASR in German." NULL means
//   "Perform ASR." (the model infers the language).
// max_tokens: maximum generated text tokens (0 = default 1024).
char* lfm3_audio_transcribe(struct lfm3_audio_context* ctx, const float* samples, int n_samples,
                            const char* system_prompt, int max_tokens);

// Build the model's ASR system prompt for a language. lang may be an ISO-639-1
// code ("de"), an English language name ("German"), NULL/""/"auto" (→ "Perform
// ASR."). Returns a malloc'd string the caller frees.
char* lfm3_audio_asr_prompt(const char* lang);

int lfm3_audio_n_mels(struct lfm3_audio_context* ctx);
int lfm3_audio_sample_rate(struct lfm3_audio_context* ctx);

// ---- Stage-level entry points (crispasr-diff) ----
//
// Every stage is delivered row-major as (rows, cols). Stage names (must match
// tools/reference_backends/lfm3_audio.py):
//   mel                (T_mel, 128)     normalized log-mel, time-major
//   enc_downsample     (T_enc, 768)     downsampler lin_out output
//   enc_layer_<i>      (T_enc, 768)     after encoder layer i (0..16)
//   enc_out            (T_enc, 768)     after the encoder's final RMSNorm
//   proj_out           (T_enc, 2048)    projector output (the audio embeds)
//   llm_input_embeds   (T_prompt, 2048) prompt embeds with audio spliced in
//   llm_layer_<i>      (T_prompt, 2048) after backbone layer i (0..23), prefill
//   llm_out_norm       (T_prompt, 2048) after the backbone's final RMSNorm
//   llm_logits_last    (1, 128000)      prefill logits at the last position
// plus integer sequences delivered through the same callback as floats:
//   prompt_token_ids   (1, T_prompt)
//   generated_token_ids(1, n_generated) greedy decode, EOS excluded
typedef void (*lfm3_audio_stage_cb)(const char* stage_name, const float* data, int rows, int cols, void* userdata);

// Run the full ASR pipeline, invoking cb at every stage above. ref_mel (may be
// NULL) replaces the computed mel — (T_mel, n_mels) row-major — so encoder
// stages can be judged independently of the front end. Returns the transcript
// (malloc'd) or NULL.
char* lfm3_audio_run_staged(struct lfm3_audio_context* ctx, const float* samples, int n_samples,
                            const char* system_prompt, const float* ref_mel, int ref_T_mel, int max_tokens,
                            lfm3_audio_stage_cb cb, void* userdata);

// Diagnostic: teacher-forced decode (crispasr-diff rank probe). Runs the same
// pipeline, then feeds force_ids[0..n_force-1] instead of the greedy picks. Before
// each forced token, and once more after the last one, the next-token logits (with
// the decode's suppressed ids at -inf) are delivered as "step_logits" (1, vocab), so
// step k's logits are conditioned on the forced prefix force_ids[0..k-1]. The other
// stages are delivered as in lfm3_audio_run_staged. Returns the detokenized
// force_ids, or NULL on failure / an out-of-range id.
char* lfm3_audio_run_forced(struct lfm3_audio_context* ctx, const float* samples, int n_samples,
                            const char* system_prompt, const float* ref_mel, int ref_T_mel, const int32_t* force_ids,
                            int n_force, lfm3_audio_stage_cb cb, void* userdata);

#ifdef __cplusplus
}
#endif
