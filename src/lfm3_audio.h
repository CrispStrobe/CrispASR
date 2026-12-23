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

// ---- Speech output (TTS) — LFM3-Audio / LFM3-Omni AUDIO generation mode ----
//
// Needs the LiquidCodec companion GGUF (models/convert-liquid-codec-to-gguf.py;
// published next to the model files as lfm3-liquid-codec-f16.gguf). If no path
// is set, the file is looked for next to the model.
int lfm3_audio_set_codec_path(struct lfm3_audio_context* ctx, const char* codec_gguf);

struct lfm3_audio_tts_params {
    const char* system_prompt; // NULL: "Perform TTS in <language> using a <voice> voice." from language/voice
    const char* language;      // English name or ISO code ("de", "German"); NULL / "en" = "American English"
    const char* voice;         // "female" | "male"; NULL = "female"
    float temperature;         // speech codes; 0 = greedy (default 1.0, the model card's value)
    int top_k;                 // 0 = off (default 128)
    float repetition_penalty;  // per-codebook, over the last repetition_window frames (default 1.1)
    int repetition_window;     // default 4096
    int max_frames;            // 80 ms each; 0 = default 1500 (2 min)
    uint64_t seed;             // 0 = random
};
struct lfm3_audio_tts_params lfm3_audio_tts_default_params(void);

// Synthesize 24 kHz mono speech. Returns malloc'd samples (caller frees) or NULL.
float* lfm3_audio_synthesize(struct lfm3_audio_context* ctx, const char* text, struct lfm3_audio_tts_params params,
                             int* out_n_samples);

// Staged TTS for crispasr-diff. Stages (row-major (rows, cols)):
//   tts_prompt_token_ids (1, T)        prompt incl. the <|audio_start|> prefill
//   tts_hidden_0         (1, 2048)     backbone post-norm hidden that predicts frame 0
//   depth_in_<p>         (12, 1024)    frame 0, MaskGIT pass p: depth_linear(h) + code / mask embeds
//   depth_out_<p>        (12, 1024)    frame 0, pass p: depth trunk output (after its final norm)
//   depth_logits_<p>     (12, 2017)    frame 0, pass p: per-codebook logits (before penalty / sampling)
//   tts_codes            (n_frames, 12) generated frames (EOS frame excluded)
//   codec_embed          (n_frames, 512) FSQ decode -> project_out -> from_quantizer
//   codec_layer_<i>      (6*n_frames, 512) codec decoder trunk layer i (after the x6 upsampling)
//   codec_out_norm       (6*n_frames, 512)
//   codec_lin            (6*n_frames, 1282) log-magnitude | angle
//   codec_audio          (1, n_samples) final 24 kHz audio
// forced_orders (may be NULL): n_frames x 12 reveal permutations (the reference's
// torch.randperm draws) so greedy generation can be compared frame by frame;
// forced_codes (may be NULL): decode these frames instead of generating (codec-only).
float* lfm3_audio_tts_run_staged(struct lfm3_audio_context* ctx, const char* text, struct lfm3_audio_tts_params params,
                                 const int32_t* forced_orders, int n_forced_orders, const int32_t* forced_codes,
                                 int n_forced_codes, lfm3_audio_stage_cb cb, void* userdata, int* out_n_samples);

#ifdef __cplusplus
}
#endif
