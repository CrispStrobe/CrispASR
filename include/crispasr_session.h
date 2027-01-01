// crispasr_session.h — forward declarations for the session C ABI.
//
// AUTO-GENERATED from CA_EXPORT definitions in src/crispasr_c_api.cpp.
// Suppresses -Wmissing-declarations when crispasr_c_api.cpp includes this.

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef CRISPASR_SHARED
#ifdef _WIN32
#ifdef CRISPASR_BUILD
#define CRISPASR_SESSION_API __declspec(dllexport)
#else
#define CRISPASR_SESSION_API __declspec(dllimport)
#endif
#else
#define CRISPASR_SESSION_API __attribute__((visibility("default")))
#endif
#else
#define CRISPASR_SESSION_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Whisper types (defined in whisper.h, forward-declared here so this
// header is self-contained without pulling in the full whisper API).
struct whisper_context;
struct whisper_context_params;
struct whisper_full_params;
typedef struct whisper_full_params whisper_full_params;

struct crispasr_align_result;
typedef struct crispasr_align_result crispasr_align_result;
typedef struct crispasr_ultra_align_result crispasr_ultra_align_result;
struct crispasr_diarize_opts_abi;
typedef struct crispasr_diarize_opts_abi crispasr_diarize_opts_abi;
struct crispasr_diarize_seg_abi;
typedef struct crispasr_diarize_seg_abi crispasr_diarize_seg_abi;
struct crispasr_diarize_turn_abi;
typedef struct crispasr_diarize_turn_abi crispasr_diarize_turn_abi;
struct crispasr_open_params_v1;
typedef struct crispasr_open_params_v1 crispasr_open_params_v1;
struct crispasr_session;
typedef struct crispasr_session crispasr_session;
struct crispasr_session_result;
typedef struct crispasr_session_result crispasr_session_result;
struct crispasr_stream;
typedef struct crispasr_stream crispasr_stream;
struct crispasr_vad_abi_opts;
typedef struct crispasr_vad_abi_opts crispasr_vad_abi_opts;
struct parakeet_context;
typedef struct parakeet_context parakeet_context;
struct parakeet_result;
typedef struct parakeet_result parakeet_result;
struct whisper_context;
typedef struct whisper_context whisper_context;
struct whisper_context_params;
typedef struct whisper_context_params whisper_context_params;

CRISPASR_SESSION_API int crispasr_get_progress(void);
CRISPASR_SESSION_API void crispasr_reset_progress(void);

// 0.10.3+ (issue #208): per-session progress callback for long-form
// (chunked) transcription. Invoked once per finished window from within
// crispasr_session_transcribe_chunked[_lang] (and any auto-chunked long
// Parakeet transcribe) with the number of input samples processed so far
// and the total. `processed` is monotonically non-decreasing and ends at
// `total`. It is invoked on the calling (transcribe) thread — keep the
// callback fast and non-blocking; do not re-enter the session from it.
// Single-pass and non-Parakeet backends do not fire it. The module-level
// atomic (crispasr_get_progress) is updated in lockstep, so pure pollers
// (e.g. Dart FFI) get chunked progress without registering a callback.
//
// Issue #385: between the unified-dispatch switch (0.8.24) and 0.8.29 the
// default non-JA Parakeet path ran through a shared orchestrator with no
// progress hook, so neither the callback nor the atomic moved until the
// call returned. The hook now lives in the orchestrator itself, so the
// contract holds on every dispatch path — including the ones that run one
// decode over a chunk-ENCODED input (an explicit chunk_seconds > 0, and the
// JA streamed route), which report per ENCODER window and emit the final
// (total, total) only once the decode and any repair pass have returned.
// A genuinely indivisible single pass still fires nothing.
typedef void (*crispasr_progress_callback)(int processed, int total, void* user_data);

// Register (or clear, with cb == NULL) the session progress callback.
// user_data is passed back verbatim to every invocation. The pointer is
// stored, not copied; keep it valid for the duration of transcribe calls.
CRISPASR_SESSION_API void crispasr_session_set_progress_callback(crispasr_session* s, crispasr_progress_callback cb,
                                                                 void* user_data);

/// Per-segment streaming callback. Fired each time a new segment is
/// committed during transcription. The segment text and timing are
/// passed directly — the callback must copy any data it needs (the
/// pointers are valid only for the duration of the call).
typedef void (*crispasr_segment_callback)(const char* text,  // segment text (UTF-8, null-terminated)
                                          int64_t t0_cs,     // start time in centiseconds
                                          int64_t t1_cs,     // end time in centiseconds
                                          int segment_index, // 0-based segment index within this transcription
                                          void* user_data    // opaque pointer from registration
);

/// Register a per-segment streaming callback on the session.
/// Pass NULL to clear. The callback is invoked on the transcription
/// thread — it must be fast and non-blocking.
CRISPASR_SESSION_API void crispasr_session_set_segment_callback(crispasr_session* s, crispasr_segment_callback cb,
                                                                void* user_data);

/// Number of streamed segments available for polling (Dart FFI path).
/// The polling buffers are per-session; this session-less API reads the
/// session that most recently streamed via the default callbacks.
CRISPASR_SESSION_API int crispasr_get_streamed_segment_count(void);

/// Drain all buffered streamed segments into a new result. Caller owns the
/// returned pointer (free with crispasr_session_result_free). Returns NULL
/// when the buffer is empty.
CRISPASR_SESSION_API crispasr_session_result* crispasr_drain_streamed_segments(void);

/// Clear the streamed-segment buffer. Call before starting a new
/// transcription to discard stale segments from the previous run.
CRISPASR_SESSION_API void crispasr_reset_streamed_segments(void);

/// Per-token streaming callback. Fired each time the decoder produces a
/// new text token during LLM-based ASR. The token text may be a partial
/// word (BPE subword). The callback must be fast and non-blocking.
typedef void (*crispasr_token_callback)(const char* token_text, // decoded token text (UTF-8)
                                        int token_index,        // 0-based token index within current segment
                                        void* user_data);

CRISPASR_SESSION_API void crispasr_session_set_token_callback(crispasr_session* s, crispasr_token_callback cb,
                                                              void* user_data);

/// Number of streamed tokens available for polling (Dart FFI path).
CRISPASR_SESSION_API int crispasr_get_streamed_token_count(void);

/// Drain all buffered streamed tokens. Returns a buffer of null-separated
/// UTF-8 strings; *out_count receives the number of tokens. Returns NULL
/// when the buffer is empty. The returned pointer is valid until the next
/// drain call on the same session, or until the session is closed.
CRISPASR_SESSION_API const char* crispasr_drain_streamed_tokens(int* out_count);

/// Clear the streamed-token buffer.
CRISPASR_SESSION_API void crispasr_reset_streamed_tokens(void);

CRISPASR_SESSION_API void crispasr_params_set_language(whisper_full_params* p, const char* lang);
CRISPASR_SESSION_API void crispasr_params_set_translate(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_detect_language(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_token_timestamps(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_n_threads(whisper_full_params* p, int n);
CRISPASR_SESSION_API void crispasr_params_set_max_len(whisper_full_params* p, int n);
CRISPASR_SESSION_API void crispasr_params_set_best_of(whisper_full_params* p, int n);
CRISPASR_SESSION_API void crispasr_params_set_split_on_word(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_no_context(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_single_segment(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_print_realtime(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_print_progress(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_print_timestamps(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_print_special(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_suppress_blank(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_temperature(whisper_full_params* p, float t);
CRISPASR_SESSION_API void crispasr_params_set_max_tokens(whisper_full_params* p, int n);
CRISPASR_SESSION_API void crispasr_params_set_initial_prompt(whisper_full_params* p, const char* prompt);
CRISPASR_SESSION_API void crispasr_params_set_vad(whisper_full_params* p, int v);
CRISPASR_SESSION_API void crispasr_params_set_vad_model_path(whisper_full_params* p, const char* path);
CRISPASR_SESSION_API void crispasr_params_set_vad_threshold(whisper_full_params* p, float t);
CRISPASR_SESSION_API void crispasr_params_set_vad_min_speech_ms(whisper_full_params* p, int ms);
CRISPASR_SESSION_API void crispasr_params_set_vad_min_silence_ms(whisper_full_params* p, int ms);
CRISPASR_SESSION_API void crispasr_params_set_tdrz(whisper_full_params* p, int v);
CRISPASR_SESSION_API int crispasr_transcribe_parallel_by_ref(whisper_context* ctx, const whisper_full_params* params,
                                                             const float* samples, int n_samples, int n_processors);
// Enabling DTW disables incompatible flash attention; disabling DTW keeps its current setting.
CRISPASR_SESSION_API void crispasr_ctx_params_set_dtw(whisper_context_params* p, bool enable, int aheads_preset,
                                                      int n_top);
// Token times are centiseconds on the original audio timeline when VAD is used;
// unavailable negative values are preserved, including DTW timestamps.
CRISPASR_SESSION_API int64_t crispasr_token_t0(whisper_context* ctx, int i_seg, int i_tok);
CRISPASR_SESSION_API int64_t crispasr_token_t1(whisper_context* ctx, int i_seg, int i_tok);
CRISPASR_SESSION_API float crispasr_token_p(whisper_context* ctx, int i_seg, int i_tok);
CRISPASR_SESSION_API int64_t crispasr_token_dtw_t(whisper_context* ctx, int i_segment, int i_token);
CRISPASR_SESSION_API void crispasr_params_set_alt_n(whisper_full_params* p, int n);
CRISPASR_SESSION_API int crispasr_token_n_alts(whisper_context* ctx, int i_seg, int i_tok);
CRISPASR_SESSION_API int32_t crispasr_token_alt_id(whisper_context* ctx, int i_seg, int i_tok, int i_alt);
CRISPASR_SESSION_API float crispasr_token_alt_p(whisper_context* ctx, int i_seg, int i_tok, int i_alt);
CRISPASR_SESSION_API int crispasr_token_alt_text(whisper_context* ctx, int i_seg, int i_tok, int i_alt, char* out,
                                                 int out_cap);
CRISPASR_SESSION_API float crispasr_detect_language(whisper_context* ctx, const float* pcm, int n_samples,
                                                    int n_threads, char* out_code, int out_cap);
CRISPASR_SESSION_API int crispasr_vad_segments(const char* vad_model_path, const float* pcm, int n_samples,
                                               int sample_rate, float threshold, int min_speech_ms, int min_silence_ms,
                                               int n_threads, bool use_gpu, float** out_spans);
// Returns the slice count (>= 0), or negative on error: -1 bad arguments,
// -2 allocation failed, -3 the VAD model could not be loaded or detection failed.
// -3 matters because 0 ("detection succeeded, found no speech") used to be the
// answer for a missing model too, so bindings read a broken install as silence.
CRISPASR_SESSION_API int crispasr_vad_slices(const char* vad_model_path, const float* pcm, int n_samples,
                                             int sample_rate, float threshold, int min_speech_ms, int min_silence_ms,
                                             int speech_pad_ms, float max_chunk_duration_s, int n_threads,
                                             float** out_spans);
CRISPASR_SESSION_API void crispasr_vad_free(float* spans);
CRISPASR_SESSION_API int crispasr_watermark_load_model(const char* gguf_path);
CRISPASR_SESSION_API float crispasr_watermark_detect(const float* pcm, int n_samples);
CRISPASR_SESSION_API void crispasr_watermark_embed(float* pcm, int n_samples, float alpha);
CRISPASR_SESSION_API int crispasr_lcs_dedup_prefix_count(const int32_t* prev_tail_tokens, int n_prev,
                                                         const int32_t* curr_tokens, int n_curr, int min_lcs_length);
CRISPASR_SESSION_API crispasr_stream* crispasr_stream_open(whisper_context* ctx, int n_threads, int step_ms,
                                                           int length_ms, int keep_ms, const char* language,
                                                           int translate);
CRISPASR_SESSION_API void crispasr_stream_close(crispasr_stream* s);
CRISPASR_SESSION_API int crispasr_stream_feed(crispasr_stream* s, const float* pcm, int n_samples);
CRISPASR_SESSION_API int crispasr_stream_get_text(crispasr_stream* s, char* out_text, int out_cap, double* out_t0_s,
                                                  double* out_t1_s, int64_t* out_counter);
CRISPASR_SESSION_API int crispasr_stream_flush(crispasr_stream* s);
// Utterance streams (kind 4): bytes at the start of the get_text output that are committed and will
// not change; the rest is the current partial. -1 when the stream does not track it.
CRISPASR_SESSION_API int64_t crispasr_stream_get_committed_bytes(crispasr_stream* s);
CRISPASR_SESSION_API void crispasr_stream_set_live_decode(crispasr_stream* s, int enabled);
CRISPASR_SESSION_API parakeet_context* crispasr_parakeet_init(const char* model_path, int n_threads, int use_flash);
CRISPASR_SESSION_API void crispasr_parakeet_free(parakeet_context* ctx);
CRISPASR_SESSION_API parakeet_result* crispasr_parakeet_transcribe(parakeet_context* ctx, const float* pcm,
                                                                   int n_samples, int64_t t_offset_cs);
CRISPASR_SESSION_API const char* crispasr_parakeet_result_text(parakeet_result* r);
CRISPASR_SESSION_API int crispasr_parakeet_result_n_words(parakeet_result* r);
CRISPASR_SESSION_API const char* crispasr_parakeet_result_word_text(parakeet_result* r, int i);
CRISPASR_SESSION_API int64_t crispasr_parakeet_result_word_t0(parakeet_result* r, int i);
CRISPASR_SESSION_API int64_t crispasr_parakeet_result_word_t1(parakeet_result* r, int i);
CRISPASR_SESSION_API int crispasr_parakeet_result_n_tokens(parakeet_result* r);
CRISPASR_SESSION_API const char* crispasr_parakeet_result_token_text(parakeet_result* r, int i);
CRISPASR_SESSION_API int64_t crispasr_parakeet_result_token_t0(parakeet_result* r, int i);
CRISPASR_SESSION_API int64_t crispasr_parakeet_result_token_t1(parakeet_result* r, int i);
CRISPASR_SESSION_API float crispasr_parakeet_result_token_p(parakeet_result* r, int i);
CRISPASR_SESSION_API void crispasr_parakeet_result_free(parakeet_result* r);
// Issue #214: set the preferred GPU backend name ("cuda", "vulkan",
// "metal"). Call before any crispasr_session_open*. NULL or "" = auto.
CRISPASR_SESSION_API void crispasr_set_gpu_backend(const char* name);

// Returns the backend-name byte count (0 for an unknown architecture), or
// -1 for invalid arguments, -2 for an unreadable GGUF, -3 for a missing
// general.architecture key, -4 for a non-string architecture value, or -5
// if out_cap cannot hold the complete backend name plus its terminating NUL.
// A short buffer never returns a truncated name.
// After argument validation, failures leave the output string empty.
CRISPASR_SESSION_API int crispasr_detect_backend_from_gguf(const char* path, char* out_name, int out_cap);
// #433: EVERY backend that can open this file, newline-separated, primary
// first. detect_backend() above is 1:1, which is not always the whole truth —
// a voxcpm2 GGUF opens both as `voxcpm2-tts` and as `voxcpm2-vae` (the same
// loader with vae_only=true; there is no separate VAE model). Returns bytes
// written, the same errors as detect_backend(), or -5 if `out_cap` is too
// small — never a truncated list, because a silently cut list would name fewer
// backends than exist.
CRISPASR_SESSION_API int crispasr_detect_backends_from_gguf(const char* path, char* out, int out_cap);
CRISPASR_SESSION_API crispasr_session* crispasr_session_open_explicit(const char* model_path, const char* backend_name,
                                                                      int n_threads);
CRISPASR_SESSION_API crispasr_session* crispasr_session_open(const char* model_path, int n_threads);
CRISPASR_SESSION_API crispasr_session* crispasr_session_open_with_params(const char* model_path,
                                                                         const char* backend_name,
                                                                         const crispasr_open_params_v1* params);
CRISPASR_SESSION_API const char* crispasr_session_backend(crispasr_session* s);
CRISPASR_SESSION_API int crispasr_session_available_backends(char* out_csv, int out_cap);
// Acoustic language detected by the last transcribe, as an ISO-639-1 code
// (whisper only; other backends fall back to the source-language hint, then
// "unknown"). Writes into out_buf (NUL-terminated, truncated to out_cap) and
// returns the code length in bytes, or -1 on bad args. Distinct from the
// text-LID pass crispasr_text_detect_language.
CRISPASR_SESSION_API int crispasr_session_detected_language(crispasr_session* s, char* out_buf, int out_cap);
// CTC vocabulary access. crispasr_session_n_vocab returns
// the number of CTC vocabulary pieces in the loaded model (0 for backends that
// don't expose a CTC vocab); crispasr_session_token_text maps a token id in
// [0, n_vocab) to its raw piece (U+2581 word-boundary marker intact), or ""
// when out of range or unsupported. Pairs with crispasr_session_result_logits
// to detokenize a greedy CTC decode.
CRISPASR_SESSION_API int crispasr_session_n_vocab(crispasr_session* s);
CRISPASR_SESSION_API const char* crispasr_session_token_text(crispasr_session* s, int id);
CRISPASR_SESSION_API crispasr_session_result* crispasr_session_transcribe_lang(crispasr_session* s, const float* pcm,
                                                                               int n_samples, const char* language);
CRISPASR_SESSION_API crispasr_session_result* crispasr_session_transcribe(crispasr_session* s, const float* pcm,
                                                                          int n_samples);
// 0.8.7+: chunked-encode transcribe (issue #208). Forces the Parakeet
// backend through its bounded long-form path (overlapping short-window
// transcribe-and-merge for non-JA models, streamed encoder for the JA-only
// model) regardless of audio length, so long files transcribe in bounded
// time AND recover the sections a single full-length pass drops.
// `chunk_seconds <= 0` keeps the per-model defaults; otherwise it sets the
// non-JA window length / the JA streamed window. `overlap_seconds < 0`
// uses the default. For non-Parakeet backends the chunk params are inert
// and this behaves exactly like crispasr_session_transcribe[_lang].
//
// 0.8.29+ (issue #350): `chunk_seconds = 0` is "per-model defaults", NOT
// "no chunking" — reaching this entry point at all is a request for bounded
// long-form, so the non-JA single-pass cap drops from 300 s to the decoder's
// reliable ~30 s window for this call. Between 0.8.24 and 0.8.28 the unified
// dispatch collapsed the two, and such a call took ONE full-length decode
// that silently dropped whole spans of speech.
CRISPASR_SESSION_API crispasr_session_result* crispasr_session_transcribe_chunked_lang(
    crispasr_session* s, const float* pcm, int n_samples, int chunk_seconds, int overlap_seconds, const char* language);
CRISPASR_SESSION_API crispasr_session_result* crispasr_session_transcribe_chunked(crispasr_session* s, const float* pcm,
                                                                                  int n_samples, int chunk_seconds,
                                                                                  int overlap_seconds);
// A requested VAD load/detection failure returns NULL without running ASR.
// Successful VAD with no speech returns a valid empty result. A NULL/empty
// vad_model_path keeps direct transcription. Result timestamps refer to the
// original audio, including when VAD retains only one speech slice.
CRISPASR_SESSION_API crispasr_session_result* crispasr_session_transcribe_vad_lang(
    crispasr_session* s, const float* pcm, int n_samples, int sample_rate, const char* vad_model_path,
    const crispasr_vad_abi_opts* opts_or_null, const char* language);
CRISPASR_SESSION_API crispasr_session_result* crispasr_session_transcribe_vad(
    crispasr_session* s, const float* pcm, int n_samples, int sample_rate, const char* vad_model_path,
    const crispasr_vad_abi_opts* opts_or_null);
CRISPASR_SESSION_API int crispasr_diarize_segments_abi(const float* left_pcm, const float* right_pcm, int32_t n_samples,
                                                       int32_t is_stereo, crispasr_diarize_seg_abi* segs,
                                                       int32_t n_segs, const crispasr_diarize_opts_abi* opts);
// 0.8.30+ (issue #395): diarize AND hand back the speaker turns the method
// derived from the audio, so a caller can split one of its own segments that
// spans a speaker change — labelling alone can never resolve finer than the
// segment grid the caller sent in. FoxNose (method 4) and Sortformer (method 5,
// #466) derive turns; the
// other methods report 0, which is not an error.
//
// A NEW SYMBOL rather than a signature change, so the existing ABI stays
// stable (same append-only convention as crispasr_diarize_opts_abi).
// `out_turns == NULL, n_turns_cap == 0, out_n_turns == NULL` behaves exactly
// like crispasr_diarize_segments_abi.
//
// `out_n_turns`, when non-NULL, always receives the TOTAL turn count — also
// when it exceeds n_turns_cap, so a caller can size and retry (at the cost of
// a second full pass: the ABI keeps no state between calls). `out_turns`,
// when non-NULL, receives up to n_turns_cap turns.
//
// Turn timestamps are centiseconds on the SAME absolute timeline as
// crispasr_diarize_seg_abi (i.e. `opts->slice_t0_cs` is already added back),
// so turns and caller segments compare directly.
//
// Returns 0 on success, 2 when a turn buffer was given and could not hold
// every turn (the segments are still fully labelled and the first n_turns_cap
// turns are still written), 1 on model load failure, -1 on invalid arguments.
CRISPASR_SESSION_API int crispasr_diarize_segments_turns_abi(const float* left_pcm, const float* right_pcm,
                                                             int32_t n_samples, int32_t is_stereo,
                                                             crispasr_diarize_seg_abi* segs, int32_t n_segs,
                                                             const crispasr_diarize_opts_abi* opts,
                                                             crispasr_diarize_turn_abi* out_turns, int32_t n_turns_cap,
                                                             int32_t* out_n_turns);
CRISPASR_SESSION_API int crispasr_detect_language_pcm(const float* samples, int32_t n_samples, int32_t method,
                                                      const char* model_path, int32_t n_threads, int32_t use_gpu,
                                                      int32_t gpu_device, int32_t flash_attn, char* out_lang_buf,
                                                      int32_t out_lang_cap, float* out_confidence);
// Denoise 16 kHz mono float PCM into caller-owned 16 kHz output of the same length.
// Resampling to RNNoise's internal 48 kHz rate and back is handled internally.
CRISPASR_SESSION_API int crispasr_enhance_audio_rnnoise(const float* in_pcm, int32_t n_samples, float* out_pcm,
                                                        int32_t out_cap);
CRISPASR_SESSION_API int crispasr_text_detect_language(const char* text, const char* model_path, int32_t n_threads,
                                                       char* out_label_buf, int32_t out_label_cap,
                                                       float* out_confidence);
// Nemotron Original CPU reference GGUF is selected by architecture and
// requires CRISPASR_NEMOTRON_FA_TOKENIZER=ON. Explicit ASCII-whitespace
// units are preserved (presegment CJK); mono 16 kHz, 0.01–120 s.
// Word times use the existing bounded centisecond ABI. The Hybrid companion
// and intervals that cannot be represented on this grid return null.
CRISPASR_SESSION_API crispasr_align_result* crispasr_align_words_abi(const char* aligner_model, const char* transcript,
                                                                     const float* samples, int32_t n_samples,
                                                                     int64_t t_offset_cs, int32_t n_threads);
// Explicit two-GGUF native Hybrid F32 CPU diagnostic (not CUDA BF16).
// Same PCM, text, offset and result accessors/free as crispasr_align_words_abi.
// Requires both pinned reference bundles and CRISPASR_NEMOTRON_FA_TOKENIZER=ON.
CRISPASR_SESSION_API crispasr_align_result* crispasr_align_words_nemotron_hybrid_f32_abi(
    const char* original, const char* companion, const char* transcript, const float* samples, int32_t n_samples,
    int64_t t_offset_cs, int32_t n_threads);
CRISPASR_SESSION_API int crispasr_align_result_n_words(crispasr_align_result* r);
CRISPASR_SESSION_API const char* crispasr_align_result_word_text(crispasr_align_result* r, int i);
CRISPASR_SESSION_API int64_t crispasr_align_result_word_t0(crispasr_align_result* r, int i);
CRISPASR_SESSION_API int64_t crispasr_align_result_word_t1(crispasr_align_result* r, int i);
// Measured original-codepoint spans for wav2vec2-family CTC alignment.
// Count is zero for unsupported/romanized words and other aligner families.
// Times are absolute centiseconds; invalid indices return empty text / zero.
CRISPASR_SESSION_API int crispasr_align_result_n_characters(crispasr_align_result* r, int word);
CRISPASR_SESSION_API const char* crispasr_align_result_character_text(crispasr_align_result* r, int word, int i);
CRISPASR_SESSION_API int64_t crispasr_align_result_character_t0(crispasr_align_result* r, int word, int i);
CRISPASR_SESSION_API int64_t crispasr_align_result_character_t1(crispasr_align_result* r, int word, int i);
CRISPASR_SESSION_API void crispasr_align_result_free(crispasr_align_result* r);
// Experimental Ultra alignment with a separately converted local-head GGUF.
// Audio is mono 16 kHz, limited to 120 seconds; times are milliseconds.
// A null result means invalid input, load failure or alignment failure.
CRISPASR_SESSION_API crispasr_ultra_align_result* crispasr_align_words_ultra_abi(const char* aligner_model,
                                                                                 const char* head_model,
                                                                                 const char* transcript,
                                                                                 const float* samples,
                                                                                 int32_t n_samples, int32_t n_threads);
CRISPASR_SESSION_API int crispasr_ultra_align_result_n_words(const crispasr_ultra_align_result* r);
CRISPASR_SESSION_API const char* crispasr_ultra_align_result_word_text(const crispasr_ultra_align_result* r, int i);
CRISPASR_SESSION_API double crispasr_ultra_align_result_word_start_ms(const crispasr_ultra_align_result* r, int i);
CRISPASR_SESSION_API double crispasr_ultra_align_result_word_end_ms(const crispasr_ultra_align_result* r, int i);
CRISPASR_SESSION_API void crispasr_ultra_align_result_free(crispasr_ultra_align_result* r);
CRISPASR_SESSION_API int crispasr_cache_ensure_file_abi(const char* filename, const char* url, int32_t quiet,
                                                        const char* cache_dir_override, char* out_buf, int32_t out_cap);
CRISPASR_SESSION_API int crispasr_cache_dir_abi(const char* cache_dir_override, char* out_buf, int32_t out_cap);
CRISPASR_SESSION_API int crispasr_registry_lookup_abi(const char* backend, char* out_filename, int32_t filename_cap,
                                                      char* out_url, int32_t url_cap, char* out_size, int32_t size_cap);
CRISPASR_SESSION_API int crispasr_registry_lookup_by_filename_abi(const char* filename, char* out_filename,
                                                                  int32_t filename_cap, char* out_url, int32_t url_cap,
                                                                  char* out_size, int32_t size_cap);
CRISPASR_SESSION_API int crispasr_registry_list_backends_abi(char* out_csv, int32_t out_cap);

// #433: what VERBS can this backend perform? detect_backend() returns a name
// only, and several backends serve more than one purpose (voxcpm: tts + s2s;
// gemma: asr + translate). Capabilities are comma-separated names such as
// "tts,voice-cloning,auto-download".
//   crispasr_backend_caps_abi:      one backend. >=0 = length, -3 = unknown name.
//   crispasr_backend_caps_list_abi: all of them, "<name>\t<caps>\n" per line.
//                                   Call with (nullptr, 0) to SIZE it: the return
//                                   is the negative required byte count. A too-small
//                                   buffer returns the same, so a caller never has
//                                   to guess and a truncation can never pass as data.
CRISPASR_SESSION_API int crispasr_backend_caps_abi(const char* backend, char* out_csv, int32_t out_cap);
CRISPASR_SESSION_API int crispasr_backend_caps_list_abi(char* out_buf, int32_t out_cap);

// CRVS01: Versioned engine and model-bundle suitability contract (`crispasr.suitability.v1`).
// Evaluates static declarations and local cache readiness without loading models,
// downloading, creating GPU contexts, or leaking local filesystem paths.
//   backend == NULL or "" -> all backends; otherwise one backend (canonical or alias).
//   cache_dir == NULL or "" -> default CrispASR cache dir.
//   accepted_license == NULL or "" -> falls back to CRISPASR_ACCEPT_LICENSE env var.
//   Call with (out_json == NULL || out_cap <= 0) to SIZE it: returns negative required bytes.
//   On success returns >= 0 byte length written (excluding NUL).
CRISPASR_SESSION_API int crispasr_suitability_json_abi(const char* backend, const char* cache_dir,
                                                       const char* accepted_license, char* out_json, int32_t out_cap);
// Same contract with a JSON request object for request-level control/format preflight
// (e.g. `{"voice_cloning":true,"tts_speed":1.2,"steps":8,"output_format":"wav"}`).
// Returns -4 if request_json is malformed.
CRISPASR_SESSION_API int crispasr_suitability_check_abi(const char* backend, const char* request_json,
                                                        const char* cache_dir, const char* accepted_license,
                                                        char* out_json, int32_t out_cap);
typedef enum crispasr_registry_artifact_kind {
    CRISPASR_REGISTRY_ARTIFACT_PRIMARY = 0,
    CRISPASR_REGISTRY_ARTIFACT_COMPANION = 1,
    CRISPASR_REGISTRY_ARTIFACT_EXTRA = 2,
} crispasr_registry_artifact_kind;
// Return the artifact count for a backend's exact `-m auto` default bundle,
// or 0 when the backend is unknown. On success, also writes the canonical
// backend key and registry licence (which may be empty). Negative values are
// argument/buffer errors.
CRISPASR_SESSION_API int crispasr_registry_default_bundle_info_abi(const char* backend, char* out_backend,
                                                                   int32_t backend_cap, char* out_license,
                                                                   int32_t license_cap,
                                                                   int32_t* out_requires_acceptance);
// Return one default-bundle artifact by index. 0 = success, 1 = unknown
// backend/index, -1 = invalid arguments, 2 = an output buffer is too small.
CRISPASR_SESSION_API int crispasr_registry_default_bundle_artifact_abi(const char* backend, int32_t index,
                                                                       int32_t* out_kind, char* out_filename,
                                                                       int32_t filename_cap, char* out_url,
                                                                       int32_t url_cap, char* out_size,
                                                                       int32_t size_cap);
CRISPASR_SESSION_API int crispasr_session_result_n_segments(crispasr_session_result* r);
// Result text is valid UTF-8. Malformed decoded bytes are replaced with U+FFFD
// after token assembly; valid text, word counts, timings and confidence survive.
CRISPASR_SESSION_API const char* crispasr_session_result_segment_text(crispasr_session_result* r, int i);
CRISPASR_SESSION_API int64_t crispasr_session_result_segment_t0(crispasr_session_result* r, int i);
CRISPASR_SESSION_API int64_t crispasr_session_result_segment_t1(crispasr_session_result* r, int i);
// #300: native per-segment speaker label from a backend that diarizes on its
// own — the "(Speaker N) " form (with the trailing space, as the CLI prefixes
// it), or "" when the backend produced none. Never NULL, so a caller can print
// it unconditionally. Populated today by vibevoice, whose model answers with a
// Start/End/Speaker/Content array; other backends leave it empty. The ordinals
// are CHUNK-LOCAL: "Speaker 1" in one transcribe call is not guaranteed to be
// the same voice as "Speaker 1" in the next, since no cross-chunk clustering
// runs here (use crispasr_diarize_* for that).
CRISPASR_SESSION_API const char* crispasr_session_result_segment_speaker(crispasr_session_result* r, int i);
CRISPASR_SESSION_API int crispasr_session_result_n_words(crispasr_session_result* r, int i_seg);
CRISPASR_SESSION_API const char* crispasr_session_result_word_text(crispasr_session_result* r, int i_seg, int i_word);
CRISPASR_SESSION_API int64_t crispasr_session_result_word_t0(crispasr_session_result* r, int i_seg, int i_word);
CRISPASR_SESSION_API int64_t crispasr_session_result_word_t1(crispasr_session_result* r, int i_seg, int i_word);
CRISPASR_SESSION_API float crispasr_session_result_word_p(crispasr_session_result* r, int i_seg, int i_word);
// Native token metadata (#549). Empty for backends/routes without token output.
// t0/t1 use centiseconds; negative means unavailable (never interpolate).
// Token text may contain a UTF-8 byte fragment: concatenate bytes before decoding
// to reconstruct the transcript. Returned pointers live until result_free.
CRISPASR_SESSION_API int crispasr_session_result_n_tokens(crispasr_session_result* r, int i_seg);
CRISPASR_SESSION_API const char* crispasr_session_result_token_text(crispasr_session_result* r, int i_seg, int i_token);
CRISPASR_SESSION_API int64_t crispasr_session_result_token_t0(crispasr_session_result* r, int i_seg, int i_token);
CRISPASR_SESSION_API int64_t crispasr_session_result_token_t1(crispasr_session_result* r, int i_seg, int i_token);
CRISPASR_SESSION_API float crispasr_session_result_token_p(crispasr_session_result* r, int i_seg, int i_token);
// Release the process-wide forced-aligner cache. Safe to repeat; waits for an
// active alignment to finish. The next alignment reloads its requested model.
CRISPASR_SESSION_API void crispasr_free_aligner_cache(void);
// Whisper's per-segment no-speech probability (the <|nospeech|> token
// posterior) in [0, 1]. Only the whisper backend populates it; other backends
// and out-of-range indices return the -1.0 sentinel ("no data").
CRISPASR_SESSION_API float crispasr_session_result_segment_no_speech_prob(crispasr_session_result* r, int i_seg);
// Per-frame CTC logits (opted in via crispasr_session_set_return_logits) for
// backends that produce a dense CTC grid (Omni CTC, wav2vec2/hubert/data2vec,
// canary-ctc, FireRed-ASR). Frame-major: logits[t * n_logit_vocab + v]. Raw
// pre-softmax for Omni, wav2vec2 and FireRed-ASR; log-probabilities for
// canary-ctc. FireRed-ASR scores come from its auxiliary encoder head.
// _logits returns NULL when no grid was captured.
CRISPASR_SESSION_API int crispasr_session_result_n_logit_frames(crispasr_session_result* r);
CRISPASR_SESSION_API int crispasr_session_result_n_logit_vocab(crispasr_session_result* r);
CRISPASR_SESSION_API const float* crispasr_session_result_logits(crispasr_session_result* r);
CRISPASR_SESSION_API int crispasr_session_result_word_n_alts(crispasr_session_result* r, int i_seg, int i_word);
CRISPASR_SESSION_API const char* crispasr_session_result_word_alt_text(crispasr_session_result* r, int i_seg,
                                                                       int i_word, int i_alt);
CRISPASR_SESSION_API float crispasr_session_result_word_alt_p(crispasr_session_result* r, int i_seg, int i_word,
                                                              int i_alt);
CRISPASR_SESSION_API void crispasr_session_result_free(crispasr_session_result* r);
// Issue #257: parakeet/canary local-attention window in encoder frames (~80 ms
// each) — NeMo change_attention_model("rel_pos_local_attn", [left, right]).
// Bounds long-audio encoder memory to O(T·window) instead of O(T²). Negative
// values = full attention; INT_MIN,INT_MIN = clear (use the model default).
// No-op for non-parakeet backends. Returns 0 on success.
CRISPASR_SESSION_API int crispasr_session_set_parakeet_att_context(crispasr_session* s, int left, int right);
// Audio context size (in 20ms frames, e.g. 1024; 0 = all/1500). Bounds Whisper
// encoder evaluation context for batch and streaming decodes. Returns 0 on success.
CRISPASR_SESSION_API int crispasr_session_set_audio_ctx(crispasr_session* s, int audio_ctx);
// Strided window refresh interval for Hikari streaming (0 = exact sliding, K > 0 = strided).
// Returns 0 on success.
CRISPASR_SESSION_API int crispasr_session_set_hikari_refresh_stride(crispasr_session* s, int stride);
// Set the active backend's companion codec/tokenizer model. For OmniVoice this
// is its HiggsAudioV2 tokenizer; for Chatterbox it is S3Gen; for Pokka the Japanese
// companions from cstr/pokka-ja-dict (call once per file: pokka-ja-dict.gguf, the
// Open JTalk dictionary, and pokka-ja-sudachi.gguf; also found via
// CRISPASR_POKKA_JA_DICT / CRISPASR_POKKA_JA_SUDACHI or next to the model).
CRISPASR_SESSION_API int crispasr_session_set_codec_path(crispasr_session* s, const char* path);
// Set the active TTS backend's voice from its native format. Chatterbox accepts
// a conditioning GGUF or reference WAV; Pocket-TTS accepts a reference WAV or
// an official prepared *.safetensors voice state; OmniVoice accepts a reference
// WAV and uses ref_text_or_null as its transcript. Returns -3 when the active backend
// has no voice-setting implementation.
CRISPASR_SESSION_API int crispasr_session_set_voice(crispasr_session* s, const char* path,
                                                    const char* ref_text_or_null);

// #432: same thing, from samples you already hold — no temp file of your own.
// `pcm` is mono float32 at `sample_rate`; `ref_text_or_null` follows the same
// rule as above (required for WAV-style cloning on backends that need it).
//
// The library serialises the samples to a temp WAV internally and routes them
// through crispasr_session_set_voice, so consent handling and the Art. 50(4)
// marking behave identically for both entry points — a clone must not acquire a
// different audit trail by arriving as a buffer instead of a path.
CRISPASR_SESSION_API int crispasr_session_set_voice_samples(crispasr_session* s, const float* pcm, int32_t n_samples,
                                                            int32_t sample_rate, const char* ref_text_or_null);
// #201: configure the TADA encoder + aligner GGUFs used for on-the-fly voice
// cloning, i.e. crispasr_session_set_voice(s, "ref.wav", "<transcript>") on a
// TADA session. The .wav clone path is opt-in (experimental) — enable it with
// the env var CRISPASR_TADA_WAV_CLONE=1; otherwise a .wav voice is rejected as
// before. Either path may be NULL to clear it and fall back to
// auto-resolution (next to the model, then the cache dir). The aligner is
// language-specific (tada-aligner-<lang>.gguf); the language follows the
// session's source-language hint. No-op (returns -1) for non-TADA sessions.
CRISPASR_SESSION_API int crispasr_session_tada_set_makeref_models(crispasr_session* s, const char* encoder_gguf,
                                                                  const char* aligner_gguf);
CRISPASR_SESSION_API int crispasr_session_set_speaker_name(crispasr_session* s, const char* name);
CRISPASR_SESSION_API int crispasr_session_set_speaker_id(crispasr_session* s, int id);
CRISPASR_SESSION_API int crispasr_session_n_speakers(crispasr_session* s);
CRISPASR_SESSION_API const char* crispasr_session_get_speaker_name(crispasr_session* s, int i);
CRISPASR_SESSION_API int crispasr_session_set_instruct(crispasr_session* s, const char* instruct);
// #316: synthesize `phonemes` verbatim instead of phonemizing the text — the
// seam between text processing and the acoustic model. Use it to reproduce
// another implementation's pronunciation exactly, or to separate "the G2P is
// wrong" from "the model is wrong". Empty clears. Returns -2 (soft no-op) when
// phonemes-in call; kokoro and piper do.
CRISPASR_SESSION_API int crispasr_session_set_tts_phonemes(crispasr_session* s, const char* phonemes);

// Pad N ms of silence at the beginning of TTS output. Useful to bypass VLC playback bugs
// where it drops the first ~1.5s of audio while parsing a large C2PA chunk.
CRISPASR_SESSION_API void crispasr_session_set_tts_pad_silence_ms(crispasr_session* s, int ms);

CRISPASR_SESSION_API int crispasr_session_is_custom_voice(crispasr_session* s);
CRISPASR_SESSION_API int crispasr_session_is_voice_design(crispasr_session* s);
// UNMARKED synthesis — hard-refused unless crispasr_session_accept_marking_responsibility() was called first.
CRISPASR_SESSION_API float* crispasr_session_synthesize_raw(crispasr_session* s, const char* text, int* out_n_samples);
CRISPASR_SESSION_API float* crispasr_session_synthesize(crispasr_session* s, const char* text, int* out_n_samples);
// Attest acceptance of AI-content marking/disclosure duty (required for _raw); recorded for audit.
CRISPASR_SESSION_API int crispasr_session_accept_marking_responsibility(crispasr_session* s, const char* attestation);
// Declare whose voice the current PRESET voice is: "real_person" | "synthetic" |
// "unknown". A preset can be an identifiable individual (a named donor, a corpus
// speaker), which makes its output a deep fake under Art. 3(60) even though no
// recording passed through a baker — so "not a clone" is not the same as
// "nothing to disclose". Setting real_person makes the Art. 50(4) reminder fire
// for a non-cloned voice; it does NOT require a consent attestation, because the
// donor's agreement to the training is settled upstream and you cannot attest to
// it. Returns 0, -1 on a bad session, -2 on an unrecognised value.
CRISPASR_SESSION_API int crispasr_session_set_speaker_identity(crispasr_session* s, const char* identity);

// ─── Spoken AI-disclosure for voice clones (EU AI Act Art. 50(4)) ──────
//
// synthesize() watermarks every clip, which discharges the machine-readable
// marking duty (Art. 50(2)). Art. 50(4) additionally requires a VISIBLE OR
// AUDIBLE disclosure when the output is a deepfake — a watermark alone does not
// satisfy it. The CLI and the HTTP server prepend a spoken disclaimer to cloned
// output automatically; the ABI does not, because the neutral-voice synthesis
// that requires cannot be done portably once a clone voice is applied to the
// backend. On the ABI that duty is yours, and these two calls are the tools.
//
// Synthesizing with a clone voice set and no accept_marking_responsibility()
// logs a one-time [MARKING] warning rather than refusing.

// The canonical disclosure string (English), identical to the CLI's. Static; never NULL.
// Use it for a visible label — Art. 50(5) requires disclosures to meet
// accessibility requirements, and audio-only is not accessible to a deaf user.
CRISPASR_SESSION_API const char* crispasr_session_disclaimer_text(void);

// The disclosure synthesized in this session's NEUTRAL voice and, where a
// translation exists, in its target (else source) language, for you to
// prepend to cloned output. MUST be called BEFORE crispasr_session_set_voice()
// installs a cloning voice — it returns NULL afterwards (see
// crispasr_session_last_synth_error), because a disclaimer spoken in the cloned voice
// would make the output more deceptive rather than less. Caller owns the
// buffer; free with crispasr_pcm_free().
CRISPASR_SESSION_API float* crispasr_session_get_disclaimer_pcm(crispasr_session* s, int* out_n_samples);

// Streaming synthesis: fires `cb` once per sentence chunk with that chunk's
// watermarked PCM (backend-native sample rate, same as synthesize) as it is
// produced. The PCM is owned by the call and freed after `cb` returns — copy
// it if you need to keep it. `is_final` is 1 on the last chunk. Returns 0 on
// success, -1 on bad args.
typedef void (*crispasr_pcm_stream_cb)(const float* pcm, int n_samples, int is_final, void* user_data);
CRISPASR_SESSION_API int crispasr_session_synthesize_streaming(crispasr_session* s, const char* text,
                                                               crispasr_pcm_stream_cb cb, void* user_data);

CRISPASR_SESSION_API void crispasr_pcm_free(float* pcm);
CRISPASR_SESSION_API float* crispasr_session_speech_to_speech(crispasr_session* s, const float* in_samples,
                                                              int n_in_samples, char** out_text, int* out_n_samples);
CRISPASR_SESSION_API int crispasr_session_set_hotwords(crispasr_session* s, const char* hotwords, float boost);

// Source separation: split audio into N stems (drums, bass, other, vocals).
// Input: stereo interleaved PCM at the model's native rate (44100 Hz for htdemucs).
// Returns stem count (>0) on success, -1 on error. Call crispasr_session_separate_stem
// to retrieve individual stem PCM after a successful separate call.
CRISPASR_SESSION_API int crispasr_session_separate(crispasr_session* s, const float* pcm_stereo, int n_samples);
CRISPASR_SESSION_API int crispasr_session_separate_n_stems(crispasr_session* s);
CRISPASR_SESSION_API const char* crispasr_session_separate_stem_name(crispasr_session* s, int stem_idx);
// Returns pointer to interleaved stereo PCM for stem_idx. Owned by the session;
// valid until the next separate() call or session close. *out_n_samples receives
// the per-channel sample count.
CRISPASR_SESSION_API const float* crispasr_session_separate_stem(crispasr_session* s, int stem_idx, int* out_n_samples);
CRISPASR_SESSION_API int crispasr_session_separate_sample_rate(crispasr_session* s);

// Pitch (F0) estimation: monophonic pitch track from mono PCM at the model's
// native rate (16000 Hz for crepe). `hop_ms` <= 0 uses the model default (10 ms).
// Returns the frame count (>0) on success, -1 on error. Frames stay valid until
// the next pitch() call or session close.
CRISPASR_SESSION_API int crispasr_session_pitch(crispasr_session* s, const float* pcm_16k, int n_samples, float hop_ms);
CRISPASR_SESSION_API int crispasr_session_pitch_n_frames(crispasr_session* s);
// Single frame by index. Any out_* pointer may be NULL. Returns 0 on success.
CRISPASR_SESSION_API int crispasr_session_pitch_frame(crispasr_session* s, int idx, float* out_time_ms,
                                                      float* out_f0_hz, float* out_voiced_prob);
// Flat view of every frame: 3 floats per frame {time_ms, f0_hz, voiced_prob},
// frame-major. Owned by the session. *out_n_frames receives the frame count.
CRISPASR_SESSION_API const float* crispasr_session_pitch_frames(crispasr_session* s, int* out_n_frames);
CRISPASR_SESSION_API int crispasr_session_pitch_sample_rate(crispasr_session* s);

// Voice conversion (SVC, RVC). Input is CONTENTVEC FEATURES, not audio: the
// consumer owns the content encoder, which is why this has no CLI verb.
// `content` is n_frames * content_dim frame-major; `f0_hz` is n_frames values
// in Hz with 0.0 marking unvoiced (the coarse mel-quantised pitch is derived
// internally — those constants are model-side and replicating them in the
// caller guarantees drift). Returns the sample count (>0), -1 on error.
//
// STOCHASTIC BY DESIGN. Pass NULL for both noise buffers in production. Passing
// explicit buffers replays a specific draw, which is the only way to compare
// against another implementation — waveform correlation against a reference run
// is invalid here because the reference disagrees with itself.
//   noise_zp   : inter_channels * n_frames, or NULL
//   noise_sine : n_frames * upsample_product, or NULL
CRISPASR_SESSION_API int crispasr_session_convert(crispasr_session* s, const float* content, int n_frames,
                                                  const float* f0_hz, int speaker_id, const float* noise_zp,
                                                  const float* noise_sine);
// Session-owned mono PCM from the last convert(), at convert_sample_rate().
CRISPASR_SESSION_API const float* crispasr_session_convert_audio(crispasr_session* s, int* out_n_samples);
// 256 (v1, layer 9 + final_proj) or 768 (v2, final layer). Check this against
// your encoder before calling: a v1/v2 mismatch is silent otherwise.
CRISPASR_SESSION_API int crispasr_session_convert_content_dim(crispasr_session* s);
CRISPASR_SESSION_API int crispasr_session_convert_n_speakers(crispasr_session* s);
// The checkpoint's native rate (32k/40k/48k) — not a constant.
CRISPASR_SESSION_API int crispasr_session_convert_sample_rate(crispasr_session* s);
// Explicit replay noise uses [inter_channels, n_frames] and
// [n_frames, upsample_product] row-major arrays respectively.
CRISPASR_SESSION_API int crispasr_session_convert_inter_channels(crispasr_session* s);
CRISPASR_SESSION_API int crispasr_session_convert_upsample_product(crispasr_session* s);

// Chord recognition: mono PCM at any rate (resampled internally to the
// model's 22050 Hz) -> a chord timeline. Returns the span count (>0) on
// success, 0 for "ran, found nothing", -1 on error or a backend with no
// chord arm.
//
// NOTE ON WEIGHTS: the shipped BTC weights are CC-BY-NC-SA (trained on
// Isophonics et al.), so they are NOT licensed for commercial use even though
// this library is MIT. The registry refuses to download them without an
// explicit licence acceptance (CLI: --accept-license cc-by-nc-sa-4.0; env:
// CRISPASR_ACCEPT_LICENSE). A commercial product must ship its own weights.
// --- Guitar tablature (tabcnn) -------------------------------------------
//
// EMISSION SCORES, not a decided tablature. crispasr_session_tab() runs the
// model and returns the frame count; crispasr_session_tab_emissions() hands
// back a flat [frame][string][class] grid of LOG-probabilities, valid until the
// next call or session close. The constrained Viterbi/DP that turns those into
// a playable fingering (one note per string, fret range, capo, hand span) is
// yours — argmaxing this grid ignores every playability constraint.
//
// Weights are CC BY 4.0 (EGSet12, https://zenodo.org/records/11406378): attribution
// required when redistributing.
CRISPASR_SESSION_API int crispasr_session_tab(crispasr_session* s, const float* pcm, int n_samples, int sample_rate);
CRISPASR_SESSION_API int crispasr_session_tab_n_frames(crispasr_session* s);
CRISPASR_SESSION_API const float* crispasr_session_tab_emissions(crispasr_session* s, int* out_n_frames,
                                                                 int* out_n_strings, int* out_n_classes);
// Class index meaning "string not played" — read it, never assume it.
CRISPASR_SESSION_API int crispasr_session_tab_silent_class(crispasr_session* s);
CRISPASR_SESSION_API float crispasr_session_tab_frame_period(crispasr_session* s);
// Open-string MIDI pitch per string (0 = lowest), or -1 if unknown.
CRISPASR_SESSION_API int crispasr_session_tab_string_open_midi(crispasr_session* s, int string);

CRISPASR_SESSION_API int crispasr_session_chords(crispasr_session* s, const float* pcm, int n_samples, int sample_rate);
CRISPASR_SESSION_API int crispasr_session_chords_n_spans(crispasr_session* s);
// Flat, session-owned view of the last result: 4 floats per span, span-major,
// as {start_ms, end_ms, label, confidence}. Valid until the next
// crispasr_session_chords call or session close. `label` is an index into the
// vocabulary and is a float for the same reason piano_notes' midi_note is —
// a mixed int/float struct misreads through a flat float view. Resolve it to
// a chord name with crispasr_session_chords_span_name.
CRISPASR_SESSION_API const float* crispasr_session_chords_spans(crispasr_session* s, int* out_n_spans);
// Chord name for span `idx`, e.g. "C", "Am", "G:7", or "N" for no-chord.
// Session-owned; NULL if idx is out of range.
CRISPASR_SESSION_API const char* crispasr_session_chords_span_name(crispasr_session* s, int idx);
// 25 (maj/min + N) or 170 (full quality set). The shipped default is 170; set
// CRISPASR_BTC_MAJ_MIN=1 to collapse the output to maj/min.
CRISPASR_SESSION_API int crispasr_session_chords_vocab_size(crispasr_session* s);

// Beat and downbeat tracking: mono PCM at the model's native rate (22050 Hz
// for beat-this) -> a beat grid. Returns the beat count, or -1 on error, on a
// sample-rate mismatch, or on a backend with no beat arm.
//
// NO DBN. The postprocessing is peak-picking only, which is the point of the
// model: madmom's Dynamic Bayesian Network is Boeck-patented and licensed
// non-commercially, so a beat tracker that used one could not ship in a
// commercial product. beat-this is MIT for code AND weights and depends on no
// part of madmom, so unlike the chord arm above there is no licence gate here.
CRISPASR_SESSION_API int crispasr_session_beats(crispasr_session* s, const float* pcm, int n_samples, int sample_rate);
CRISPASR_SESSION_API int crispasr_session_beats_n_events(crispasr_session* s);
// Flat, session-owned view of the last result: 2 floats per beat, beat-major,
// as {time_s, is_downbeat}. Valid until the next crispasr_session_beats call
// or session close. is_downbeat is 0.0f or 1.0f — a float, for the same reason
// chords' label is: a mixed int/float struct misreads through a flat view.
//
// EVERY DOWNBEAT IS ALSO A BEAT. The postprocessor snaps each downbeat onto
// its nearest beat, so the downbeats are a strict subset and callers never
// have to merge two lists to reconstruct the grid.
CRISPASR_SESSION_API const float* crispasr_session_beats_events(crispasr_session* s, int* out_n_events);
// Median-interval tempo estimate in BPM from the last result, or 0 with fewer
// than two beats. Median rather than mean: a single missed or doubled beat
// skews a mean badly and both are routine.
CRISPASR_SESSION_API float crispasr_session_beats_tempo_bpm(crispasr_session* s);
// Native input rate the loaded beat model expects, in Hz (22050 for
// beat-this), or 0 when the backend has no beat arm — so it doubles as a
// capability probe. crispasr_session_beats REJECTS a mismatch rather than
// resampling: silently resampling audio would move every beat time.
CRISPASR_SESSION_API int crispasr_session_beats_sample_rate(crispasr_session* s);

// Polyphonic note transcription: mono PCM at the model's native rate
// -> note events. Served by piano-transcription (16000 Hz), basic-pitch
// (22050) and MT3 (16000) alike; query crispasr_session_piano_sample_rate
// rather than assuming, and note the pcm_16k parameter name is a fossil of
// the first backend to use this entry point.
//
// Returns note count (>0) on success, 0 for "ran, found nothing", -1 on error
// or a backend with no piano arm. Retrieve the notes with
// crispasr_session_piano_notes after a successful call.
//
// This exists so consumers get STRUCTURED note events. The CLI adapter renders
// each note into a crispasr_segment whose text reads like "C4 v=80"; parsing
// that string back into a note is lossy and was never the intended seam.
CRISPASR_SESSION_API int crispasr_session_piano(crispasr_session* s, const float* pcm_16k, int n_samples);
CRISPASR_SESSION_API int crispasr_session_piano_n_notes(crispasr_session* s);
// Flat, session-owned view of the last result: 4 floats per note, note-major,
// as {onset_ms, offset_ms, midi_note, velocity}. Valid until the next
// crispasr_session_piano call or session close — copy if you need to keep it.
//
// All four fields are float even though midi_note and velocity are logically
// integers. That is deliberate: a mixed int/float struct read through a flat
// float view misreads the int lanes, and this layout lets a binding do one
// typed-array read (the same reason crispasr_session_pitch_frames is flat).
// midi_note is 21-108 (A0-C8); velocity is 0-127.
CRISPASR_SESSION_API const float* crispasr_session_piano_notes(crispasr_session* s, int* out_n_notes);
// GM program per note, session-owned, parallel to crispasr_session_piano_notes
// and the same length in notes. Valid until the next crispasr_session_piano
// call or session close.
//
//   0-127  General MIDI program — which instrument played the note
//   128    percussion (GM channel 10), which carries no meaningful program
//   -1     the model does not identify an instrument
//
// A separate array rather than a fifth float in the note record, because
// widening that record would break every existing reader of this ABI. A
// caller that does not ask is unaffected.
//
// Only MT3 fills this with real values; piano-transcription and basic-pitch
// report -1 throughout. -1 rather than 0 because 0 is "Acoustic Grand Piano"
// and would be indistinguishable from a genuine answer.
CRISPASR_SESSION_API const int* crispasr_session_piano_note_programs(crispasr_session* s, int* out_n_notes);
CRISPASR_SESSION_API int crispasr_session_piano_sample_rate(crispasr_session* s);
CRISPASR_SESSION_API const char* crispasr_session_last_synth_error(crispasr_session* s);
CRISPASR_SESSION_API char* crispasr_session_translate_text(crispasr_session* s, const char* text, const char* src_lang,
                                                           const char* tgt_lang, int max_tokens);
CRISPASR_SESSION_API void crispasr_session_translate_text_free(char* text);
// Streaming implementation: 0 unavailable, 1 rolling windows, 2 persistent
// model caches, 3 text-prefix streaming, 4 utterance stream (any other ASR
// backend: an energy VAD splits the audio into utterances, the open one is
// re-transcribed every step_ms as a partial and committed on a pause; utterances
// over max(length_ms, 20 s) are committed at a word boundary 2 s before their
// end; get_text returns the committed transcript plus the current partial, whose
// last words may still change). Model session must outlive its stream; only one
// active stream/inference call per model session is supported.
CRISPASR_SESSION_API int crispasr_session_stream_kind(crispasr_session* s);
CRISPASR_SESSION_API crispasr_stream* crispasr_session_stream_open(crispasr_session* s, int n_threads, int step_ms,
                                                                   int length_ms, int keep_ms, const char* language,
                                                                   int translate);
CRISPASR_SESSION_API void crispasr_session_close(crispasr_session* s);
// Standalone punctuation restoration. `model` is a --punc-model value: an
// alias (auto|firered|fullstop|punctuate-all|pcs; auto-downloaded) or a .gguf
// path of the FireRedPunc family or PCS - dispatched on general.architecture.
// Returns NULL for anything that is not a loadable punctuation model.
CRISPASR_SESSION_API void* crispasr_punc_init(const char* model);
CRISPASR_SESSION_API const char* crispasr_punc_process(void* ctx, const char* text);
CRISPASR_SESSION_API void crispasr_punc_free_text(const char* text);
CRISPASR_SESSION_API void crispasr_punc_free(void* ctx);
CRISPASR_SESSION_API void* crispasr_punc_init(const char*);
CRISPASR_SESSION_API const char* crispasr_punc_process(void*, const char*);
CRISPASR_SESSION_API void crispasr_punc_free_text(const char*);
CRISPASR_SESSION_API void crispasr_punc_free(void*);
CRISPASR_SESSION_API void* crispasr_truecase_init(const char* model_path);
CRISPASR_SESSION_API const char* crispasr_truecase_process(void* ctx, const char* text);
CRISPASR_SESSION_API void crispasr_truecase_free_text(const char* text);
CRISPASR_SESSION_API void crispasr_truecase_free(void* ctx);
CRISPASR_SESSION_API void* crispasr_truecase_init(const char* model_path);
CRISPASR_SESSION_API const char* crispasr_truecase_process(void* ctx, const char* text);
CRISPASR_SESSION_API void crispasr_truecase_free_text(const char* text);
CRISPASR_SESSION_API void crispasr_truecase_free(void* ctx);
CRISPASR_SESSION_API void* crispasr_truecase_init(const char*);
CRISPASR_SESSION_API const char* crispasr_truecase_process(void*, const char*);
CRISPASR_SESSION_API void crispasr_truecase_free_text(const char*);
CRISPASR_SESSION_API void crispasr_truecase_free(void*);
CRISPASR_SESSION_API void* crispasr_pcs_init(const char* model_path);
CRISPASR_SESSION_API const char* crispasr_pcs_process(void* ctx, const char* text);
CRISPASR_SESSION_API void crispasr_pcs_free_text(const char* text);
CRISPASR_SESSION_API void crispasr_pcs_free(void* ctx);
CRISPASR_SESSION_API void* crispasr_pcs_init(const char*);
CRISPASR_SESSION_API const char* crispasr_pcs_process(void*, const char*);
CRISPASR_SESSION_API void crispasr_pcs_free_text(const char*);
CRISPASR_SESSION_API void crispasr_pcs_free(void*);
CRISPASR_SESSION_API int crispasr_transcribe_parallel(struct whisper_context* ctx, struct whisper_full_params params,
                                                      const float* samples, int n_samples, int n_processors);
CRISPASR_SESSION_API const char* crispasr_c_api_version(void);
CRISPASR_SESSION_API const char* crispasr_dart_helpers_version(void);
CRISPASR_SESSION_API bool crispasr_kokoro_lang_is_german_abi(const char* lang);
CRISPASR_SESSION_API bool crispasr_kokoro_lang_has_native_voice_abi(const char* lang);
CRISPASR_SESSION_API int crispasr_kokoro_resolve_model_for_lang_abi(const char* model_path, const char* lang,
                                                                    char* out_path, int out_path_len);
CRISPASR_SESSION_API int crispasr_kokoro_resolve_fallback_voice_abi(const char* model_path, const char* lang,
                                                                    char* out_path, int out_path_len, char* out_picked,
                                                                    int out_picked_len);
CRISPASR_SESSION_API int crispasr_session_kokoro_clear_phoneme_cache(crispasr_session* s);
CRISPASR_SESSION_API bool crispasr_kokoro_lang_is_german_abi(const char*);
CRISPASR_SESSION_API bool crispasr_kokoro_lang_has_native_voice_abi(const char*);
CRISPASR_SESSION_API int crispasr_kokoro_resolve_model_for_lang_abi(const char*, const char*, char*, int);
CRISPASR_SESSION_API int crispasr_kokoro_resolve_fallback_voice_abi(const char*, const char*, char*, int, char*, int);
CRISPASR_SESSION_API int crispasr_session_kokoro_clear_phoneme_cache(crispasr_session*);
CRISPASR_SESSION_API int crispasr_session_set_source_language(crispasr_session* s, const char* lang);
CRISPASR_SESSION_API int crispasr_session_set_target_language(crispasr_session* s, const char* lang);
// Sticky transcript mode. Cohere Transcribe 2: "verbatim" (default) or "clean" (drops fillers and
// repetitions). "" or NULL restores the default; -2 = unknown mode; other backends ignore it.
CRISPASR_SESSION_API int crispasr_session_set_transcript_mode(crispasr_session* s, const char* mode);
// Word timestamps on (default) or off. Cohere Transcribe 2 skips its timestamp heads and alignment when
// off (segments then have no words); other backends ignore it.
CRISPASR_SESSION_API int crispasr_session_set_word_timestamps(crispasr_session* s, int enabled);
// #329 — the language a voice-cloning REFERENCE clip is spoken in (ISO-ish;
// "" or NULL clears). Cross-lingual TTS backends (cosyvoice3) compare it to the
// requested output language and, when they differ, drop the reference
// transcript so the clone speaks the target language instead of carrying the
// reference's accent. Optional: the backend otherwise infers it from the voice
// bank or the reference transcript, which cannot answer for a short one.
CRISPASR_SESSION_API int crispasr_session_set_tts_reference_language(crispasr_session* s, const char* lang);
CRISPASR_SESSION_API int crispasr_session_set_punctuation(crispasr_session* s, int enable);
// Select + load a punctuation-restoration model (alias auto|firered|fullstop|
// punctuate-all|pcs, or a .gguf path; "none"/NULL unloads). Auto-downloads on
// first use. Restores punctuation on backends that emit none (parakeet, CTC).
// Returns 0 on success/unload, -1 bad handle, -2 load failed, -3 not compiled.
CRISPASR_SESSION_API int crispasr_session_set_punc_model(crispasr_session* s, const char* punc_model);
CRISPASR_SESSION_API int crispasr_session_set_translate(crispasr_session* s, int enable);
CRISPASR_SESSION_API int crispasr_session_set_ask(crispasr_session* s, const char* prompt);
CRISPASR_SESSION_API int crispasr_session_set_temperature(crispasr_session* s, float temperature, uint64_t seed);
CRISPASR_SESSION_API int crispasr_session_set_tts_seed(crispasr_session* s, uint64_t seed);
CRISPASR_SESSION_API int crispasr_session_set_tts_steps(crispasr_session* s, int steps);
CRISPASR_SESSION_API int crispasr_session_set_tts_cfg_scale(crispasr_session* s, float scale);
CRISPASR_SESSION_API int crispasr_session_set_tts_num_candidates(crispasr_session* s, int n);
CRISPASR_SESSION_API int crispasr_session_set_g2p_dict(crispasr_session* s, const char* source);
CRISPASR_SESSION_API int crispasr_session_set_top_p(crispasr_session* s, float top_p);
CRISPASR_SESSION_API int crispasr_session_set_min_p(crispasr_session* s, float min_p);
CRISPASR_SESSION_API int crispasr_session_set_repetition_penalty(crispasr_session* s, float r);
CRISPASR_SESSION_API int crispasr_session_set_top_k(crispasr_session* s, int top_k);
CRISPASR_SESSION_API int crispasr_session_set_do_sample(crispasr_session* s, int enable);
CRISPASR_SESSION_API int crispasr_session_set_cfg_weight(crispasr_session* s, float cfg_weight);
CRISPASR_SESSION_API int crispasr_session_set_tts_noise_temp(crispasr_session* s, float noise_temp);
CRISPASR_SESSION_API int crispasr_session_set_exaggeration(crispasr_session* s, float exaggeration);
CRISPASR_SESSION_API int crispasr_session_set_max_speech_tokens(crispasr_session* s, int n);
// Issue #360: the floor counterpart to set_max_speech_tokens. UNITS are the
// backend's own AR decode step — NOT samples, NOT milliseconds. Today only the
// MOSS TTS backends consume it, where one unit is an audio-codec frame at
// sampling_rate / downsample_rate (24000 / 1920 = 12.5 Hz on the shipped
// models), i.e. 80 ms per frame, so n = 25 floors the output at ~2 s. It works
// by masking the audio-end token until n frames exist, so it bounds the decode
// rather than padding the result. Other backends return -2.
CRISPASR_SESSION_API int crispasr_session_set_min_speech_tokens(crispasr_session* s, int n);
CRISPASR_SESSION_API int crispasr_session_set_length_scale(crispasr_session* s, float scale);
CRISPASR_SESSION_API int crispasr_session_set_best_of(crispasr_session* s, int n);
CRISPASR_SESSION_API int crispasr_session_set_max_new_tokens(crispasr_session* s, int n);
// Auto-chunking controls for long audio (issue #574).
// enabled: 1 = enable, 0 = disable, < 0 = reset to default / env var.
// chunk_seconds: > 0 sets chunk window in seconds; <= 0 resets to default (30 s; voxtral 120 s).
CRISPASR_SESSION_API int crispasr_session_set_autochunk(crispasr_session* s, int enabled, int chunk_seconds);
// Piece-proportional token budget for chunked audio (issue #574).
// rate > 0: each piece gets max(minimum, round(rate * piece_duration_seconds)).
// If an explicit flat cap was set via crispasr_session_set_max_new_tokens, it acts as an upper ceiling.
// rate <= 0 disables dynamic token budgets.
CRISPASR_SESSION_API int crispasr_session_set_max_new_tokens_per_second(crispasr_session* s, float rate, int minimum);
CRISPASR_SESSION_API int crispasr_session_set_frequency_penalty(crispasr_session* s, float penalty);
CRISPASR_SESSION_API int crispasr_session_set_beam_size(crispasr_session* s, int n);
CRISPASR_SESSION_API int crispasr_session_set_return_logits(crispasr_session* s, int enable);
CRISPASR_SESSION_API int crispasr_session_set_grammar_text(crispasr_session* s, const char* gbnf_text,
                                                           const char* root_rule, float penalty);
// No end-of-text until the grammar is complete (whisper; off by default).
CRISPASR_SESSION_API int crispasr_session_set_grammar_strict(crispasr_session* s, int strict);
// log P(text | audio) for each candidate text, teacher-forced; the audio is
// encoded once (whisper only; returns -10 for other backends).
CRISPASR_SESSION_API int crispasr_session_score_texts(crispasr_session* s, const float* pcm, int n_samples,
                                                      const char* language, const char* initial_prompt,
                                                      const char** texts, int n_texts, float* out_logprobs,
                                                      int* out_n_tokens);
CRISPASR_SESSION_API int crispasr_session_set_fallback_thresholds(crispasr_session* s, float entropy_thold,
                                                                  float logprob_thold, float no_speech_thold,
                                                                  float temperature_inc);
CRISPASR_SESSION_API int crispasr_session_set_alt_n(crispasr_session* s, int n);
CRISPASR_SESSION_API int crispasr_session_set_whisper_decode_extras(crispasr_session* s, int suppress_nst,
                                                                    const char* suppress_regex,
                                                                    int carry_initial_prompt);
CRISPASR_SESSION_API int crispasr_session_detect_language(crispasr_session* s, const float* pcm, int n_samples,
                                                          const char* lid_model_path, int method, char* out_lang,
                                                          int out_lang_cap, float* out_prob);
CRISPASR_SESSION_API void* crispasr_titanet_init(const char* model_path, int32_t n_threads);
CRISPASR_SESSION_API void crispasr_titanet_free(void* ctx);
CRISPASR_SESSION_API int32_t crispasr_titanet_embed(void* ctx, const float* pcm_16k, int32_t n_samples, float* out);
CRISPASR_SESSION_API float crispasr_titanet_cosine_sim(const float* a, const float* b, int32_t dim);
// Speaker database — closed-roster, consent-gated (issue #266).
// `expected_names_csv` is the comma-separated roster of enrolled
// participants the caller asserts are present in the audio (e.g.
// "Alice,Bob"); the db is narrowed to exactly those profiles.
// `consent_attested` affirms a lawful basis + explicit consent from
// every enrolled person (GDPR Art. 9). Open 1:N identification is
// deliberately unsupported: crispasr_speaker_db_open refuses without
// both, and the legacy ungated _load/_enroll symbols below refuse at
// runtime (kept so old callers fail loudly, not at link time).
CRISPASR_SESSION_API void* crispasr_speaker_db_open(const char* dir_path, const char* expected_names_csv,
                                                    int32_t consent_attested);
CRISPASR_SESSION_API void crispasr_speaker_db_free(void* db);
CRISPASR_SESSION_API int32_t crispasr_speaker_db_count(const void* db);
CRISPASR_SESSION_API float crispasr_speaker_db_match(const void* db, const float* embedding, int32_t dim,
                                                     float threshold, char* out_name, int32_t out_cap);
CRISPASR_SESSION_API int32_t crispasr_speaker_db_enroll2(const char* dir_path, const char* name, const float* embedding,
                                                         int32_t dim, int32_t consent_attested);
// Legacy (pre-#266) entry points — always refuse at runtime.
CRISPASR_SESSION_API void* crispasr_speaker_db_load(const char* dir_path);
CRISPASR_SESSION_API int32_t crispasr_speaker_db_enroll(const char* dir_path, const char* name, const float* embedding,
                                                        int32_t dim);
CRISPASR_SESSION_API void* crispasr_speaker_embedder_make_abi(const char* model_spec, int32_t n_threads,
                                                              const char* cache_dir);
CRISPASR_SESSION_API void crispasr_speaker_embedder_free_abi(void* embedder);
CRISPASR_SESSION_API int32_t crispasr_speaker_embedder_dim_abi(const void* embedder);
CRISPASR_SESSION_API int32_t crispasr_speaker_embedder_embed_abi(void* embedder, const float* pcm_16k,
                                                                 int32_t n_samples, float* out);
CRISPASR_SESSION_API const char* crispasr_speaker_embedder_name_abi(const void* embedder);
CRISPASR_SESSION_API int32_t crispasr_speaker_cluster_abi(const float* embeddings, int32_t n, int32_t dim,
                                                          float merge_threshold, int32_t max_speakers,
                                                          int32_t* labels_out);
CRISPASR_SESSION_API void* crispasr_pyannote_cache_compute_abi(const float* full_audio, int32_t n_samples,
                                                               const char* model_path, int32_t n_threads);
CRISPASR_SESSION_API void crispasr_pyannote_cache_free_abi(void* cache);
CRISPASR_SESSION_API int32_t crispasr_pyannote_cache_apply_abi(const void* cache, int64_t slice_t0_cs,
                                                               crispasr_diarize_seg_abi* segs, int32_t n_segs);

#ifdef __cplusplus
}
#endif
