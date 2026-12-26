// pokka_tts.h -- C API for Pokka TTS (bgub/pokka, Apache-2.0): Pokka Mini (91M backbone) and
// Pokka (421M), multilingual streaming TTS on continuous 32-dim Mimi latents at 12.5 Hz, 24 kHz.
//
// Pipeline (docs/pokka/PLAN.md has every block with file:line citations):
//   text --(pokka_frontend: normalizer 5.0.2, en-US/en-GB IPA lexicon, POS heteronyms, tokenizer-v5 BPE)--> ids
//   prefix = [bos_before_voice ; voice_latents @ speaker_proj^T ; embed(ids)]          (bidirectional, Prefix-LM)
//   per frame: x = input_linear(prev latent | bos_emb) -> 12L/28L GQA transformer (RMSNorm 4-norm sandwich,
//              gated attention, value residual, QK-norm, full interleaved RoPE) -> out_norm -> h
//              eos = out_eos(h); lat = noise + flow_net(h, s=0, t=1, noise)   (1-step LSD, noise ~ N(0, temp))
//   audio = Vocos(lat * emb_std + emb_mean)  (ConvNeXt x10 @ 100 Hz + 4-quarter iSTFT, n_fft 960 / hop 240)
//
// One GGUF (general.architecture = "pokka") holds backbone + flow head + Vocos + Mimi encoder + voice presets
// + tokenizer + English frontend assets (models/convert-pokka-to-gguf.py).
//
// Runtime in src/pokka_tts.cpp: preset voices, and voice cloning through the Mimi encoder.

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct pokka_tts_context;

struct pokka_tts_context_params {
    int n_threads;
    int verbosity; // 0 silent, 1 normal, 2 verbose
    bool use_gpu;  // false => CPU backend
    // Sampling / stopping (defaults = PokkaTTS.generate + the pokka._native engine; GGUF pokka.gen.* keys).
    float temperature;        // noise variance; noise std = sqrt(temperature). Default 0.25. 0 = deterministic.
    uint64_t seed;            // Threefry2x32 (MLX-compatible, rust/pokka-core/src/sampling.rs). Default 470.
                              // Chunk i of a long text uses seed + i, as the upstream runtime does.
    float eos_threshold;      // raw out_eos logit threshold (no sigmoid). Default -4.0.
    int min_steps_before_eos; // EOS cannot trigger before this frame. Default 6.
    int steps_after_eos;      // frames generated after the EOS frame, EOS frame included. Default 2.
    int max_steps;            // hard cap per chunk. Default 300.
    // Long-text handling (split_text_for_tts + post-processing).
    int max_tokens_per_chunk;    // 0 (default) = per language: 280, 110 for yue
    int min_tokens_per_chunk;    // short sentences are merged below this many tokens. Default 25.
    bool trim_silence;           // trim_chunk_silence() per chunk. Default true.
    int pause_samples;           // silence between sentence chunks. Default 5280 (0.22 s).
    int paragraph_pause_samples; // between paragraphs. Default 10800 (0.45 s).
    int edge_fade_samples;       // half-cosine fade at each chunk edge. Default 120 (5 ms).
};

struct pokka_tts_context_params pokka_tts_context_default_params(void);

// Load a "pokka" GGUF. Returns NULL (and prints why) on failure.
struct pokka_tts_context* pokka_tts_init_from_file(const char* path_model, struct pokka_tts_context_params params);

void pokka_tts_free(struct pokka_tts_context* ctx);

// ---- voices -------------------------------------------------------------------------------------------
// Built-in presets (GGUF voice.<id> tensors + pokka.voices.* metadata).
int pokka_tts_n_voices(struct pokka_tts_context* ctx);
const char* pokka_tts_voice_id(struct pokka_tts_context* ctx, int i);   // e.g. "en-us-f"
const char* pokka_tts_voice_info(struct pokka_tts_context* ctx, int i); // "name\tlang\tvariety\tgender\tlicense"

// Select the voice for subsequent synthesis. `voice` is a preset id ("en-gb-m"), a language ("en") or a
// variety ("en-GB", "pt-BR"), resolved like rust/pokka-core/src/model.rs resolve_voice + voices.json defaults.
// voice NULL / "" (the default state): every pokka_tts_synthesize uses the default preset of ITS language /
// variety ("auto": detected from the text), and fails when the model has no voice for that language.
// Returns 0 on success.
int pokka_tts_set_voice(struct pokka_tts_context* ctx, const char* voice, const char* variety);

// Voice cloning: mono 24 kHz reference audio -> Mimi encoder -> [T, 32] latents (first 5 s are used).
// Requires the Mimi encoder in the GGUF (pokka.has_voice_cloning). Returns 0 on success.
int pokka_tts_set_voice_pcm(struct pokka_tts_context* ctx, const float* pcm_24k, int n_samples);

// Raw [n_frames, 32] voice latents (a saved preset / an encoded clip). Returns 0 on success.
int pokka_tts_set_voice_latents(struct pokka_tts_context* ctx, const float* latents, int n_frames);

// Encode the current voice reference audio to latents without selecting it (caller frees with pokka_tts_pcm_free).
float* pokka_tts_encode_voice(struct pokka_tts_context* ctx, const float* pcm_24k, int n_samples, int* out_n_frames);

// Staged encode for the diff harness: delivers clone_seanet (T_enc, 512), clone_xfmr (T_enc, 512) and
// voice_latents (T, 32) through `cb` (see pokka_tts_run_staged). Same input contract as pokka_tts_encode_voice.
typedef void (*pokka_tts_stage_cb)(const char* stage_name, const float* data, int rows, int cols, void* userdata);
float* pokka_tts_encode_voice_staged(struct pokka_tts_context* ctx, const float* pcm_24k, int n_samples,
                                     pokka_tts_stage_cb cb, void* userdata, int* out_n_frames);
// ---- Japanese ------------------------------------------------------------------------------------------
// Japanese text needs the Open JTalk dictionary companion (pokka-ja-dict.gguf, ~103 MB, or its extracted
// directory). It is looked up at init in CRISPASR_POKKA_JA_DICT and next to the model; this sets it explicitly
// (a .gguf is extracted once, sha256-checked, into "<stem>-<sha12>/" beside it). Returns 0 on success.
int pokka_tts_set_ja_dict(struct pokka_tts_context* ctx, const char* path);
// 1 when synthesizing `text` in `language` ("ja", or "auto" detecting Japanese) needs the dictionary and none is
// loaded -- callers that can download (the CLI) fetch it then; 0 otherwise.
int pokka_tts_needs_japanese_dict(struct pokka_tts_context* ctx, const char* text, const char* language);
// The Sudachi companion (pokka-ja-sudachi.gguf, ~193 MB: sudachidict_core + SudachiPy resources; looked up in
// CRISPASR_POKKA_JA_SUDACHI and next to the model) makes the readings follow upstream exactly: pyopenjtalk-plus's
// Sudachi homograph pass and unknown-kanji word readings. Without it they follow pyopenjtalk-plus with
// use_sudachi_kanji_yomi=False (differs on ~0.3 % of spans). Same path rules as the dictionary; returns 0 on success.
int pokka_tts_set_ja_sudachi(struct pokka_tts_context* ctx, const char* path);
// 1 when `text` in `language` is Japanese and no Sudachi companion is set; 0 otherwise.
int pokka_tts_needs_japanese_sudachi(struct pokka_tts_context* ctx, const char* text, const char* language);

// ---- text ---------------------------------------------------------------------------------------------
// Frontend only: token ids for ONE chunk, [<|lang:xx|>, <|var:yy|>?, ...]. language "en" (stage 1);
// variety "en-US" | "en-GB" | "en-AU" | NULL. NULL = no <|var|> token + the en-US lexicon, exactly what the
// upstream `pokka` CLI / PokkaTTS.generate() do when no variety is given.
// Writes up to max_ids ids, returns the total count (call with out_ids = NULL to size), < 0 on error.
int pokka_tts_encode_text(struct pokka_tts_context* ctx, const char* text, const char* language, const char* variety,
                          int32_t* out_ids, int max_ids);

// ---- synthesis ----------------------------------------------------------------------------------------
// Full text -> 24 kHz mono PCM: split_text_for_tts chunking, per-chunk generation (seed + chunk index),
// trim_chunk_silence, edge fades, sentence/paragraph pauses. Uses the voice set with pokka_tts_set_voice*
// (default: the language/variety default preset). Returns malloc'd samples; free with pokka_tts_pcm_free().
// language: "de", "en", ...; NULL/"" = "en"; "auto" = detected once from the whole text, "en" if in doubt or
// if the model has no voice for it; a regional tag carries the variety ("en-GB" == language "en" + variety "en-GB") so callers that only have one language string (CLI -l, session target language)
// need no parsing of their own. All long-text orchestration lives here, not in the CLI / C-ABI adapters.
float* pokka_tts_synthesize(struct pokka_tts_context* ctx, const char* text, const char* language, const char* variety,
                            int* out_n_samples);

// The same synthesis delivered chunk by chunk (upstream's sentence plan): `cb` gets each chunk's 24 kHz PCM, with
// the pause that follows it, as soon as the chunk is done -- the pieces concatenate to exactly what
// pokka_tts_synthesize returns. The PCM is owned by the call (copy it to keep it). `is_final` is 1 on the last
// chunk; a nonzero return from `cb` stops the synthesis. Returns the number of chunks delivered, -1 on error.
typedef int (*pokka_tts_chunk_cb)(const float* pcm, int n_samples, int is_final, void* user_data);
int pokka_tts_synthesize_chunked(struct pokka_tts_context* ctx, const char* text, const char* language,
                                 const char* variety, pokka_tts_chunk_cb cb, void* user_data);

// Streaming synthesis as upstream's stream(): each chunk's audio is decoded as the frames are generated and handed
// to `cb` in blocks -- the first after 3 frames (~0.25 s of audio), then every 4 frames (0.32 s) -- trimmed by
// upstream's streaming silence trimmer (so the result differs from pokka_tts_synthesize at chunk edges, as
// upstream's stream() differs from its generate()). Same callback contract as pokka_tts_synthesize_chunked;
// returns the number of blocks delivered, -1 on error.
int pokka_tts_synthesize_stream(struct pokka_tts_context* ctx, const char* text, const char* language,
                                const char* variety, pokka_tts_chunk_cb cb, void* user_data);

// One chunk of token ids -> raw audio (no trim / fade): the upstream PokkaModel::synthesize_tokens.
float* pokka_tts_synthesize_tokens(struct pokka_tts_context* ctx, const int32_t* ids, int n_ids, uint64_t seed,
                                   int* out_n_samples, int* out_n_frames);

void pokka_tts_pcm_free(float* pcm);

// Runtime tweaks.
void pokka_tts_set_temperature(struct pokka_tts_context* ctx, float temperature);
void pokka_tts_set_seed(struct pokka_tts_context* ctx, uint64_t seed);
int pokka_tts_sample_rate(struct pokka_tts_context* ctx); // always 24000

// ---- diff harness (crispasr-diff pokka) ---------------------------------------------------------------
// Staged run of ONE chunk with every contracted intermediate delivered through `cb` (row-major rows x cols,
// float32; ids delivered as floats). Stage names == tools/reference_backends/pokka.py (docs/pokka/PLAN.md
// "Stage contract"):
//   text_embeds (N,D) voice_embeds (T_v,D) prefix_embeds (P,D) step0_input (1,D)
//   bb_layer_<i> (P+1,D) bb_out_norm (P+1,D)                       (step 0: rows 0..P-1 prefill, row P = x_bos)
//   hidden (F,D) eos_logits (F,1) noise (F,32) latents (F,32)       (every generated frame)
//   flow_t_const (1,C) flow_x_in / flow_y / flow_res_<b> (K,C) flow_vel (K,32)   (frames 0..K-1)
//   latents_denorm (F,32) vocos_pre_conv / vocos_pre_norm (F,Dv) vocos_up / vocos_block_<i> /
//   vocos_final_norm (8F,Dv) vocos_head (8F,n_fft+2) audio_raw (1,F*1920) audio (1,S)
// forced_noise (may be NULL): n_noise x 32, replayed as the per-frame noise (already * sqrt(temp)); frames
//   beyond n_noise draw from the seeded RNG.
// forced_latents (may be NULL): n_forced x 32 teacher forcing: frame k's backbone input is forced_latents[k-1]
//   (bos_emb for k = 0), generation runs exactly n_forced frames (no EOS stop), and the vocoder decodes the
//   FORCED latents (de-normalised): hidden / eos_logits / latents are comparable row by row and every vocos_*
//   stage is isolated from autoregressive drift.
// voice_latents (may be NULL => current voice): n_voice x 32.
// Returns the final audio (as stage "audio"; malloc'd, free with pokka_tts_pcm_free), NULL on error.

float* pokka_tts_run_staged(struct pokka_tts_context* ctx, const int32_t* ids, int n_ids, const float* voice_latents,
                            int n_voice, const float* forced_noise, int n_noise, const float* forced_latents,
                            int n_forced, int flow_detail_frames, pokka_tts_stage_cb cb, void* userdata,
                            int* out_n_samples);

#ifdef __cplusplus
}
#endif
