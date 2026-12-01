// jais_asr.h — public C API for the IFM/Jais-ASR ggml runtime (issue #614)
//
// Arabic-first ASR (MSA + 19 dialects, English, French, Spanish, Italian).
// Models come from GGUF files produced by:
//   `python models/convert-jais-asr-to-gguf.py --input IFM/Jais-ASR --output X.gguf`
//
// Architecture: IFM/Jais-ASR (Apache-2.0), modeling_jais_asr.py
//   Audio encoder: stock Qwen3-Omni-MoE tower (the same as MOSS-Transcribe):
//     128-mel → 3×Conv2d(stride 2, 480ch) → conv_out(7680→1280, no bias) →
//     +sinusoidal pos → 32 pre-LN layers (1280d, 20 heads, FFN 5120, windowed
//     attention) → ln_post → proj1+gelu → proj2(1280→2048).
//   Projector: LayerNorm(2048) → Linear(2048→2560) → GELU → Linear(2560→2560).
//   LM: K2-Horizon dense (36L, 2560d, 32Q/8KV, head_dim 128, SwiGLU 10240,
//     RoPE θ=1e7, no QK-norm, vocab 250624, untied lm_head). Every RMSNorm is
//     grouped: separate RMS statistics over each of `norm_groups` (2) slices.
//
// Output starts with a decision tag — `[EG]`, `[msa]`, `[en]`, ... or the
// abstention `[IFM-NoTranscript]` — which jais_asr_transcribe() strips (an
// abstention returns an empty string). jais_asr_set_language() prefills a tag.

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct jais_asr_context;

struct jais_asr_context_params {
    int n_threads;
    int verbosity; // 0=silent 1=normal 2=verbose
    bool use_gpu;
    bool flash_attn;
};

struct jais_asr_context_params jais_asr_context_default_params(void);

struct jais_asr_context* jais_asr_init_from_file(const char* path_model, struct jais_asr_context_params params);

void jais_asr_free(struct jais_asr_context* ctx);

// Transcribe raw 16 kHz mono PCM. Returns malloc'd UTF-8 string (caller owns);
// the leading decision tag is removed, and an abstention yields "".
char* jais_asr_transcribe(struct jais_asr_context* ctx, const float* samples, int n_samples);

// Per-token callback, fired for every generated token (tag tokens included).
typedef void (*jais_asr_token_cb)(int tok_id, float prob, void* userdata);
void jais_asr_transcribe_cb(struct jais_asr_context* ctx, const float* samples, int n_samples, jais_asr_token_cb cb,
                            void* userdata);

// Raw generated text of the last transcribe call, decision tag included.
const char* jais_asr_last_raw(struct jais_asr_context* ctx);

// Language prefill: "auto"/""/"ar" let the model decide (and abstain); a tag
// ("msa", "en", "fr", "es", "it", "EG", "SA", ...; case-insensitive) or an ISO
// code that maps to one tag (en, fr, es, it) is written into the prompt as
// `[TAG]`, which forces a transcript. Returns false for an unknown language.
bool jais_asr_set_language(struct jais_asr_context* ctx, const char* language);

// Beam search. 1 = greedy (default). >1 = beam search (core_beam_decode).
void jais_asr_set_beam_size(struct jais_asr_context* ctx, int beam_size);

// Forward --max-new-tokens. <= 0 keeps the checkpoint's generation_config value.
void jais_asr_set_max_new_tokens(struct jais_asr_context* ctx, int max_new_tokens);

// ---- Stage helpers for differential testing (crispasr-diff) ----

// 128-bin Whisper log-mel (n_fft 400, hop 160), no 30 s padding.
// Output: malloc'd (n_mels, T_mel) F32 row-major. Caller frees.
float* jais_asr_compute_mel(struct jais_asr_context* ctx, const float* samples, int n_samples, int* out_n_mels,
                            int* out_T_mel);

// Audio encoder (conv stem + 32 layers + ln_post + proj1/proj2).
// Returns (T_enc, output_dim=2048) F32 row-major. Caller frees.
float* jais_asr_run_encoder(struct jais_asr_context* ctx, const float* mel, int n_mels, int T_mel, int* out_T_enc,
                            int* out_d);

// Projector on encoder output. Returns (T_enc, llm_dim=2560) F32.
float* jais_asr_run_adapter(struct jais_asr_context* ctx, const float* encoder_out, int T_enc, int d_enc, int* out_T,
                            int* out_d);

// Embed tokens via the LM token table. Returns (n_tokens, llm_dim) F32.
float* jais_asr_embed_tokens(struct jais_asr_context* ctx, const int32_t* token_ids, int n_tokens);

bool jais_asr_kv_init(struct jais_asr_context* ctx, int max_ctx);
void jais_asr_kv_reset(struct jais_asr_context* ctx);

// Run LLM with KV cache. Returns last-token logits (vocab_size,) F32.
float* jais_asr_run_llm_kv(struct jais_asr_context* ctx, const float* inputs_embeds, int n_tokens, int n_past,
                           int* out_n_tokens, int* out_vocab_size);

// Token ID → string (GPT-2 byte-encoded form).
const char* jais_asr_token_text(struct jais_asr_context* ctx, int token_id);

// Prompt token ids for N audio frames (placeholders hold the audio token id),
// including the language prefill when one is set. Returns the count or -1.
int jais_asr_build_prompt(struct jais_asr_context* ctx, int n_audio, int32_t* out_ids, int max_ids);

#ifdef __cplusplus
}
#endif
