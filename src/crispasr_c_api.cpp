// CrispASR — C-ABI consumed by every CrispASR consumer: the CLI in
// `examples/cli/`, the Dart FFI binding in `flutter/crispasr/`, the Python
// ctypes binding in `python/crispasr/`, and the Rust `crispasr-sys` crate.
// These wrap the handful of whisper.h entry points that external callers
// can't reach directly (functions that take or return structs by value,
// plus convenience wrappers that would otherwise force each binding to
// mirror the full `whisper_full_params` / `whisper_token_data` layouts),
// and also expose the higher-level CrispASR session/VAD/diarize surface.
//
// Every symbol here is plain C linkage, prefixed `crispasr_` so it can't
// collide with upstream whisper.h identifiers. Keep signatures stable once
// published — these are part of CrispASR's published ABI contract shared
// across all four consumers above.

#include "crispasr_session.h"
#include "core/win_compat.h"
#include "core/ai_disclosure.h"    // the sentence, SHARED with the CLI
#include "core/arch_backend_map.h" // #335: general.architecture → backend table, SHARED with the CLI
#include "core/backend_aliases.h"
#include "core/gap_fill_policy.h"  // #605: gap-fill policy, SHARED with the CLI
#include "core/utterance_stream.h" // stream kind 4: VAD utterances over offline backends
#include "core/parakeet_gguf.h"
#include "core/bpe.h"
#include "core/utf8.h"
#include "core/asr_segment_group.h" // issue #257: output-segment grouping (parakeet --chunk-seconds)
#include "core/audio_chunking.h"    // fix/session-long-audio: energy-minima slicing for session auto-chunk
#include "core/tts_ref_cache.h"     // #334: reuse the CLI-side reference-transcript cache
#include "session_autochunk.h"      // fix/session-long-audio: pure auto-chunk applicability decision
#include "core/asr_sensitivity.h"   // §W7 sensitivity presets
#include "core/gpu_layers.h"        // core_gpu_layers::Scope (#610)
#include "core/ngram_loop_fix.h"
#include "core/asr_time_order.h"
#include "core/segment_hygiene.h" // §W2/§W5/§W6 opt-in segment cleanup    // fix/session-long-audio: collapse decode loops in merged chunks (issue #218)
#include "parakeet_orchestrate.h" // improvements Phase 1: shared parakeet transcribe orchestration
#include "core/parakeet_word_ranges.h"
#include "core/gpu_backend_pref.h" // crispasr_set_gpu_backend_pref (#214)
#include "core/audio_resample.h"   // Sidon S2S input-rate conversion
#include "core/wav_reader.h"       // fireredtts3 set_voice WAV decode

#include <atomic>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <climits> // INT_MIN (parakeet att_context_* sentinels) — issue #257
#include <cstddef> // offsetof (diarize ABI layout static_asserts) — issue #332
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <mutex>
#include <string>
#include <sstream>
#include <utility>
#include <vector>

#if defined(GGML_BACKEND_DL) && defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(GGML_BACKEND_DL) && (defined(__unix__) || defined(__APPLE__))
#include <dlfcn.h>
#endif

#include "crispasr.h"
#include "core/qwen3_prompt.h"
#include "core/qwen3_stream.h"
#include "core/gguf_loader.h"
#include <functional>
#include <memory>
#include <regex>
#include "tinyasr_runtime.h"
#include "core/backend_caps_table.h" // #433: backend -> verb lookup
#include "crispasr_vad.h"            // VAD slicing + stitching (shared with CLI)
#include "crispasr_diarize.h"        // Speaker diarization (shared with CLI)
#include "crispasr_lid.h"            // Language identification (shared with CLI)
#if defined(CRISPASR_RNNOISE)
#include "crispasr_enhance.h" // RNNoise audio enhancement (shared with CLI)
#endif
#include "text_lid_dispatch.h"        // Text-LID backend-agnostic façade (CLD3 + fastText)
#include "crispasr_aligner.h"         // CTC / forced-aligner word timings (shared with CLI)
#include "crispasr_cache.h"           // HF download + filesystem cache (shared with CLI)
#include "core/silero_context.h"      // crispasr_silero_enable_context (hikari)
#include "crispasr_model_registry.h"  // Known-model lookup (shared with CLI)
#include "crispasr_suitability.h"     // CRVS01 versioned suitability contract
#include "crispasr_punc_model.h"      // shared --punc-model alias resolution (CLI/server/C-ABI parity)
#include "core/beam_decode.h"         // Shared autoregressive beam-search decode helper
#include "core/kv_slots.h"            // Beams take their words back from copies of the KV cache
#include "core/greedy_decode.h"       // Shared autoregressive greedy decode helper
#include "core/lang_names.h"          // Shared ISO-639-1 → English language-name map
#include "core/moonshine_language.h"  // Which language a Moonshine model speaks
#include "core/tts_lang.h"            // Chatterbox cross-lingual clone predicate
#include "core/loop_guard.h"          // core_loop_guard::Guard: a decoder loop caught while it is decoded
#include "core/ngram_loop_fix.h"      // core_ngram::fix_loops (issue #218, mirrors CLI adapters)
#include "core/crispasr_c2pa.h"       // C2PA Content Credentials signing (shared with CLI; #260)
#include "core/crispasr_wav_writer.h" // WAV container + AI-provenance INFO tag (interop floor)
#include "grammar-parser.h"           // GBNF parser for grammar-constrained sampling
// Non-Whisper backend headers. Each of these lives in `src/` and is built as
// its own shared library — we link them into libwhisper privately so Dart
// only has to open one library to reach every backend. Any missing header
// in a slim build is skipped cleanly below.
#if __has_include("parakeet.h")
#include "parakeet.h"
#define CA_HAVE_PARAKEET 1
#endif
#if __has_include("nemotron.h")
#include "nemotron.h"
#include "core/nemotron_text.h"
#define CA_HAVE_NEMOTRON 1
#endif
#if __has_include("gigaam.h")
#include "gigaam.h"
#define CA_HAVE_GIGAAM 1
#endif
#if __has_include("xasr.h")
#include "xasr.h"
#define CA_HAVE_XASR 1
#endif
#if __has_include("dolphin.h")
#include "dolphin.h"
#define CA_HAVE_DOLPHIN 1
#endif
#if __has_include("canary.h")
#include "canary.h"
#define CA_HAVE_CANARY 1
#endif
#if __has_include("canary_qwen.h")
#include "canary_qwen.h"
#define CA_HAVE_CANARY_QWEN 1
#endif
#if __has_include("index_echo.h")
#include "index_echo.h"
#define CA_HAVE_INDEX_ECHO 1
#endif
#if __has_include("lfm2_audio.h")
#include "lfm2_audio.h"
#define CA_HAVE_LFM2_AUDIO 1
#endif
#if __has_include("lfm3_audio.h")
#include "lfm3_audio.h"
#define CA_HAVE_LFM3_AUDIO 1
#endif
#if __has_include("mini_omni2.h")
#include "mini_omni2.h"
#define CA_HAVE_MINI_OMNI2 1
#endif
#if __has_include("sidon.h")
#include "sidon.h"
#define CA_HAVE_SIDON 1
#endif
#if __has_include("qwen3_asr.h")
#include "qwen3_asr.h"
#include "core/qwen3_stream_model.h"
#define CA_HAVE_QWEN3 1
#endif
#if __has_include("higgs_stt.h")
#include "higgs_stt.h"
#define CA_HAVE_HIGGS_STT 1
#endif
#if __has_include("cohere.h")
#include "cohere.h"
#define CA_HAVE_COHERE 1
#endif
#if __has_include("cohere_v2.h")
#include "cohere_v2.h"
#define CA_HAVE_COHERE_V2 1
#endif
#if __has_include("granite_speech.h")
#include "granite_speech.h"
#include "core/granite_prompt.h"
#define CA_HAVE_GRANITE 1
#endif
#if __has_include("granite_nle.h")
#include "granite_nle.h"
#define CA_HAVE_GRANITE_NLE 1
#endif
#if __has_include("funasr.h")
#include "funasr.h"
#define CA_HAVE_FUNASR 1
#endif
#if __has_include("paraformer.h")
#include "paraformer.h"
#define CA_HAVE_PARAFORMER 1
#endif
#if __has_include("sensevoice.h")
#include "sensevoice.h"
#define CA_HAVE_SENSEVOICE 1
#endif
#if __has_include("canary_ctc.h")
#include "canary_ctc.h"
#define CA_HAVE_CTC 1
#endif
#if __has_include("voxtral.h")
#include "voxtral.h"
#define CA_HAVE_VOXTRAL 1
#endif
#if __has_include("voxtral4b.h")
#include "voxtral4b.h"
#define CA_HAVE_VOXTRAL4B 1
#endif
#if __has_include("voxtral_tts.h")
#include "voxtral_tts.h"
#define CA_HAVE_VOXTRAL_TTS 1
#endif
#if __has_include("wav2vec2-ggml.h")
#include "wav2vec2-ggml.h"
#define CA_HAVE_WAV2VEC2 1
#endif
#if __has_include("vibevoice.h")
#include "vibevoice.h"
#define CA_HAVE_VIBEVOICE 1
#endif
#if __has_include("kugelaudio.h")
#include "kugelaudio.h"
#define CA_HAVE_KUGELAUDIO 1
#endif
#if __has_include("zonos_tts.h")
#include "zonos_tts.h"
#define CA_HAVE_ZONOS 1
#endif
#if __has_include("qwen3_tts.h")
#include "qwen3_tts.h"
#define CA_HAVE_QWEN3_TTS 1
#endif
#if __has_include("miotts.h")
#include "miotts.h"
#define CA_HAVE_MIOTTS 1
#endif
#if __has_include("zonos3_tts.h")
#include "zonos3_tts.h"
#define CA_HAVE_ZONOS3 1
#endif
#if __has_include("arktts.h")
#include "arktts.h"
#define CA_HAVE_ARKTTS 1
#endif
#if __has_include("confucius4_tts.h")
#include "confucius4_tts.h"
#define CA_HAVE_CONFUCIUS4_TTS 1
#endif
#if __has_include("breeze_tts_2.h")
#include "breeze_tts_2.h"
#define CA_HAVE_BT2_TTS 1
#endif
#if __has_include("piano_transcription.h")
#include "piano_transcription.h"
#define CA_HAVE_PIANO_TRANSCRIPTION 1
#endif
#if __has_include("basic_pitch.h")
#include "basic_pitch.h"
#define CA_HAVE_BASIC_PITCH 1
#endif
#if __has_include("mt3.h")
#include "mt3.h"
#define CA_HAVE_MT3 1
#endif
#if __has_include("onsets_and_frames.h")
#include "onsets_and_frames.h"
#define CA_HAVE_ONSETS_AND_FRAMES 1
#endif
#if __has_include("hft_transformer.h")
#include "hft_transformer.h"
#define CA_HAVE_HFT_TRANSFORMER 1
#endif
#if __has_include("moss_tts.h")
#include "moss_tts.h"
#define CA_HAVE_MOSS_TTS 1
#endif
#if __has_include("moss_tts_local.h")
#include "moss_tts_local.h"
#define CA_HAVE_MOSS_TTS_LOCAL 1
#endif
#if __has_include("omnivoice.h")
#include "omnivoice.h"
#define CA_HAVE_OMNIVOICE 1
#endif
#if __has_include("kokoro.h")
#include "kokoro.h"
#define CA_HAVE_KOKORO 1
#endif
#if __has_include("piper_tts.h")
#include "piper_tts.h"
#define CA_HAVE_PIPER 1
#endif
#if __has_include("melotts.h")
#include "melotts.h"
#define CA_HAVE_MELOTTS 1
#endif
#if __has_include("openvoice2.h")
#include "openvoice2.h"
#define CA_HAVE_OPEN_VOICE2 1
#endif
#if __has_include("chatterbox.h")
#include "chatterbox.h"
#define CA_HAVE_CHATTERBOX 1
#endif
#if __has_include("bananamind_tts.h")
#include "bananamind_tts.h"
#define CA_HAVE_BANANAMIND_TTS 1
#endif
#if __has_include("outetts.h")
#include "outetts.h"
#define CA_HAVE_OUTETTS 1
#endif
#if __has_include("csm_tts.h")
#include "csm_tts.h"
#define CA_HAVE_CSM 1
#endif
#if __has_include("dia_tts.h")
#include "dia_tts.h"
#define CA_HAVE_DIA 1
#endif
#if __has_include("dots_tts.h")
#include "dots_tts.h"
#define CA_HAVE_DOTS_TTS 1
#endif
#if __has_include("fireredtts3_tts.h")
#include "fireredtts3_tts.h"
#define CA_HAVE_FIREREDTTS3 1
#endif
#if __has_include("pocket_tts.h")
#include "pocket_tts.h"
#define CA_HAVE_POCKET 1
#endif
#if __has_include("pokka_tts.h")
#include "pokka_tts.h"
#define CA_HAVE_POKKA 1
#endif
#if __has_include("fastpitch_tts.h")
#include "fastpitch_tts.h"
#define CA_HAVE_FASTPITCH 1
#endif
#ifdef CRISPASR_HAVE_MMS_GRC
#include "mms_grc.h"
#endif
#if __has_include("tiny_voca_tts.h")
#include "tiny_voca_tts.h"
#define CA_HAVE_TINY_VOCA 1
#endif
#if __has_include("speecht5_tts.h")
#include "speecht5_tts.h"
#define CA_HAVE_SPEECHT5 1
#endif
#if __has_include("bark_tts.h")
#include "bark_tts.h"
#define CA_HAVE_BARK 1
#endif
#if __has_include("parler_tts.h")
#include "parler_tts.h"
#define CA_HAVE_PARLER_TTS 1
#endif
#if __has_include("voxcpm2_tts.h")
#include "voxcpm2_tts.h"
#define CA_HAVE_VOXCPM2 1
#endif
#if __has_include("voxcpm2_vae.h")
#include "voxcpm2_vae.h"
#define CA_HAVE_VOXCPM2_VAE 1
#endif
#if __has_include("cosyvoice3_tts.h")
#include "cosyvoice3_tts.h"
#define CA_HAVE_COSYVOICE3 1
#endif
#if __has_include("indextts.h")
#include "indextts.h"
#define CA_HAVE_INDEXTTS 1
#endif
#if __has_include("f5_tts.h")
#include "f5_tts.h"
#define CA_HAVE_F5TTS 1
#endif
#if __has_include("irodori_tts.h")
#include "irodori_tts.h"
#define CA_HAVE_IRODORI_TTS 1
#endif
#if __has_include("supertonic_tts.h")
#include "supertonic_tts.h"
#define CA_HAVE_SUPERTONIC 1
#endif
#if __has_include("m2m100.h")
#include "m2m100.h"
#define CA_HAVE_M2M100 1
#endif
#if __has_include("t5_translate.h")
#include "t5_translate.h"
#define CA_HAVE_T5_TRANSLATE 1
#endif
#if __has_include("orpheus.h")
#include "orpheus.h"
#define CA_HAVE_ORPHEUS 1
#endif
#if __has_include("tada_tts.h")
#include "tada_tts.h"
#define CA_HAVE_TADA 1
#endif
#if __has_include("mimo_asr.h")
#include "mimo_asr.h"
#define CA_HAVE_MIMO_ASR 1
#endif
#if __has_include("ark_asr.h")
#include "ark_asr.h"
#define CA_HAVE_ARK_ASR 1
#endif
#if __has_include("moss_audio.h")
#include "moss_audio.h"
#define CA_HAVE_MOSS_AUDIO 1
#endif
#if __has_include("hojo_asr.h")
#include "hojo_asr.h"
#define CA_HAVE_HOJO_ASR 1
#endif
#if __has_include("moss_transcribe.h")
#include "moss_transcribe.h"
#define CA_HAVE_MOSS_TRANSCRIBE 1
#endif
#if __has_include("jais_asr.h")
#include "jais_asr.h"
#define CA_HAVE_JAIS_ASR 1
#endif
#if __has_include("moss_transcribe_diarize.h")
#include "moss_transcribe_diarize.h"
#include "core/moss_diarize_segments.h"
#define CA_HAVE_MOSS_DIARIZE 1
#endif
#if __has_include("dots_scribe.h")
#include "dots_scribe.h"
#define CA_HAVE_DOTS_SCRIBE 1
#endif
#if __has_include("glm_asr.h")
#include "glm_asr.h"
#define CA_HAVE_GLMASR 1
#endif
#if __has_include("mel_band_roformer.h")
#include "mel_band_roformer.h"
#define CA_HAVE_MEL_BAND_ROFORMER 1
#endif
#if __has_include("scnet.h")
#include "scnet.h"
#define CA_HAVE_SCNET 1
#endif
#if __has_include("mini_bs_roformer.h")
#include "mini_bs_roformer.h"
#define CA_HAVE_MINI_BS_ROFORMER 1
#endif
#if __has_include("mt_sidon.h")
#include "mt_sidon.h"
#define CA_HAVE_MT_SIDON 1
#endif
#if __has_include("voice_isolator.h")
#include "voice_isolator.h"
#define CA_HAVE_VOICE_ISOLATOR 1
#endif
#if __has_include("htdemucs.h")
#include "htdemucs.h"
#define CA_HAVE_HTDEMUCS 1
#endif
#if __has_include("rvc_svc.h")
#include "rvc_svc.h"
#define CA_HAVE_RVC_SVC 1
#endif
#if __has_include("meanvc2.h")
#include "meanvc2.h"
#define CA_HAVE_MEANVC2 1
#endif
#if __has_include("btc_chords.h")
#include "btc_chords.h"
#define CA_HAVE_BTC_CHORDS 1
#endif
#if __has_include("tabcnn.h")
#include "tabcnn.h"
#define CA_HAVE_TABCNN 1
#endif
#if __has_include("beat_this.h")
#include "beat_this.h"
#define CA_HAVE_BEAT_THIS 1
#endif
#if __has_include("crepe.h")
#include "crepe.h"
#define CA_HAVE_CREPE 1
#endif
#if __has_include("kyutai_stt.h")
#include "kyutai_stt.h"
#define CA_HAVE_KYUTAI 1
#endif
#if __has_include("firered_asr.h")
#include "firered_asr.h"
#define CA_HAVE_FIRERED 1
#endif
#if __has_include("moonshine.h")
#include "moonshine.h"
#define CA_HAVE_MOONSHINE 1
#endif
#if __has_include("hikari.h")
#include "hikari.h"
#define CA_HAVE_HIKARI 1
#endif
#if __has_include("omniasr.h")
#include "omniasr.h"
#define CA_HAVE_OMNIASR 1
#endif
#if __has_include("moonshine_streaming.h")
#include "moonshine_streaming.h"
#ifdef CRISPASR_HAS_ONNX
#include "moonshine_onnx.h"
#endif
#define CA_HAVE_MOONSHINE_STREAMING 1
#endif
#if __has_include("gemma4_e2b.h")
#include "gemma4_e2b.h"
#define CA_HAVE_GEMMA4_E2B 1
#endif
#if __has_include("fireredpunc.h")
#include "fireredpunc.h"
#define CA_HAVE_FIREREDPUNC 1
#endif
#if __has_include("truecaser.h")
#include "truecaser.h"
#define CA_HAVE_TRUECASER 1
#endif
#if __has_include("truecaser_lstm.h")
#include "truecaser_lstm.h"
#define CA_HAVE_TRUECASER_LSTM 1
#endif
#if __has_include("truecaser_crf.h")
#include "truecaser_crf.h"
#define CA_HAVE_TRUECASER_CRF 1
#endif
#if __has_include("pcs.h")
#include "pcs.h"
#define CA_HAVE_PCS 1
#endif
#if __has_include("titanet.h")
#include "titanet.h"
#include "speaker_db.h"
#define CA_HAVE_TITANET 1
#endif
#include "crispasr_speaker_cluster.h"
#include "crispasr_speaker_embedder.h"
#include "crispasr_diarize_internal.h"
#include "pyannote_seg.h"

// CA_EXPORT decorates every C-ABI definition in this file. It MUST expand
// to the same linkage attributes that `CRISPASR_API` (from
// `include/crispasr.h`) puts on the public declaration, otherwise MSVC
// raises `C2375: redefinition; different linkage` (Windows static build
// CI failure 2026-05-20, caught at b6ab1655). Static builds set
// CRISPASR_API to empty; shared builds set __declspec(dllexport) on the
// library side and __declspec(dllimport) on the consumer side. Reusing
// the same macro for the impl side keeps decl and definition in lock-step
// across all three configurations.
#define CA_EXPORT extern "C" CRISPASR_API

// =========================================================================
// Module-level atomic progress (0-100, -1 = idle)
// =========================================================================
//
// Dart FFI cannot use C function pointers as callbacks, so for progress
// reporting we use a shared atomic integer that Dart polls via
// crispasr_get_progress(). The whisper progress_callback writes here;
// Dart reads it at leisure.

static std::atomic<int> g_progress{-1};

CA_EXPORT int crispasr_get_progress(void) {
    return g_progress.load(std::memory_order_relaxed);
}

CA_EXPORT void crispasr_reset_progress(void) {
    g_progress.store(-1, std::memory_order_relaxed);
}

// =========================================================================
// whisper_full_params setters
// =========================================================================
//
// Dart holds the params as an opaque `Pointer<Void>` returned by
// `whisper_full_default_params_by_ref`. Rather than mirror the struct layout
// (~40 fields, volatile across upstream bumps), we expose a setter per field
// we actually care about.

CA_EXPORT void crispasr_params_set_language(whisper_full_params* p, const char* lang) {
    if (p)
        p->language = lang; // caller must keep the string alive
}
CA_EXPORT void crispasr_params_set_translate(whisper_full_params* p, int v) {
    if (p)
        p->translate = v != 0;
}
CA_EXPORT void crispasr_params_set_detect_language(whisper_full_params* p, int v) {
    if (p)
        p->detect_language = v != 0;
}
CA_EXPORT void crispasr_params_set_token_timestamps(whisper_full_params* p, int v) {
    if (p)
        p->token_timestamps = v != 0;
}
CA_EXPORT void crispasr_params_set_n_threads(whisper_full_params* p, int n) {
    if (p)
        p->n_threads = n;
}
CA_EXPORT void crispasr_params_set_max_len(whisper_full_params* p, int n) {
    if (p)
        p->max_len = n;
}
CA_EXPORT void crispasr_params_set_best_of(whisper_full_params* p, int n) {
    if (p && n > 0)
        p->greedy.best_of = n;
}
CA_EXPORT void crispasr_params_set_split_on_word(whisper_full_params* p, int v) {
    if (p)
        p->split_on_word = v != 0;
}
CA_EXPORT void crispasr_params_set_no_context(whisper_full_params* p, int v) {
    if (p)
        p->no_context = v != 0;
}
CA_EXPORT void crispasr_params_set_single_segment(whisper_full_params* p, int v) {
    if (p)
        p->single_segment = v != 0;
}
CA_EXPORT void crispasr_params_set_print_realtime(whisper_full_params* p, int v) {
    if (p)
        p->print_realtime = v != 0;
}
CA_EXPORT void crispasr_params_set_print_progress(whisper_full_params* p, int v) {
    if (p)
        p->print_progress = v != 0;
}
CA_EXPORT void crispasr_params_set_print_timestamps(whisper_full_params* p, int v) {
    if (p)
        p->print_timestamps = v != 0;
}
CA_EXPORT void crispasr_params_set_print_special(whisper_full_params* p, int v) {
    if (p)
        p->print_special = v != 0;
}
CA_EXPORT void crispasr_params_set_suppress_blank(whisper_full_params* p, int v) {
    if (p)
        p->suppress_blank = v != 0;
}
CA_EXPORT void crispasr_params_set_temperature(whisper_full_params* p, float t) {
    if (p)
        p->temperature = t;
}
CA_EXPORT void crispasr_params_set_max_tokens(whisper_full_params* p, int n) {
    if (p)
        p->max_tokens = n > 0 ? n : 0;
}
CA_EXPORT void crispasr_params_set_initial_prompt(whisper_full_params* p, const char* prompt) {
    if (p)
        p->initial_prompt = prompt; // caller owns the string
}

// VAD (crispasr built-in Silero pipeline). When enabled, whisper_full
// detects speech spans internally and only decodes those regions —
// timestamps are adjusted for the caller. Skips costly decode on silence.
CA_EXPORT void crispasr_params_set_vad(whisper_full_params* p, int v) {
    if (p)
        p->vad = v != 0;
}
CA_EXPORT void crispasr_params_set_vad_model_path(whisper_full_params* p, const char* path) {
    if (p)
        p->vad_model_path = path; // caller owns the string
}
CA_EXPORT void crispasr_params_set_vad_threshold(whisper_full_params* p, float t) {
    if (p)
        p->vad_params.threshold = t;
}
CA_EXPORT void crispasr_params_set_vad_min_speech_ms(whisper_full_params* p, int ms) {
    if (p)
        p->vad_params.min_speech_duration_ms = ms;
}
CA_EXPORT void crispasr_params_set_vad_min_silence_ms(whisper_full_params* p, int ms) {
    if (p)
        p->vad_params.min_silence_duration_ms = ms;
}

// tinydiarize (`tdrz`) — whisper's own experimental speaker-turn marker
// injection. Requires a whisper *.en.tdrz finetune. Emits `[SPEAKER_TURN]`
// tokens in-segment which the host can split on.
CA_EXPORT void crispasr_params_set_tdrz(whisper_full_params* p, int v) {
    if (p)
        p->tdrz_enable = v != 0;
}

// =========================================================================
// DTW (Dynamic Time Warping) context-params setter
// =========================================================================
//
// DTW fields live on `whisper_context_params`, set at context init. This
// setter lets Dart configure DTW token-level timestamps via a pointer to
// the params struct without mirroring its layout.

CA_EXPORT void crispasr_ctx_params_set_dtw(whisper_context_params* p, bool enable,
                                           int aheads_preset, // cast to whisper_alignment_heads_preset
                                           int n_top) {
    if (!p)
        return;
    // The native loader disables DTW when flash attention is also enabled.
    // Enabling DTW must therefore select the compatible attention path.
    if (enable)
        p->flash_attn = false;
    p->dtw_token_timestamps = enable;
    p->dtw_aheads_preset = static_cast<whisper_alignment_heads_preset>(aheads_preset);
    p->dtw_n_top = n_top;
}

// =========================================================================
// Token-level timestamp getters
// =========================================================================
//
// `whisper_full_get_token_data` returns a `whisper_token_data` *by value*,
// which Dart FFI can't handle portably. Expose each field we need as a
// scalar-returning helper.

CA_EXPORT int64_t crispasr_token_t0(whisper_context* ctx, int i_seg, int i_tok) {
    if (!ctx)
        return 0;
    return whisper_full_get_token_data(ctx, i_seg, i_tok).t0;
}
CA_EXPORT int64_t crispasr_token_t1(whisper_context* ctx, int i_seg, int i_tok) {
    if (!ctx)
        return 0;
    return whisper_full_get_token_data(ctx, i_seg, i_tok).t1;
}
CA_EXPORT float crispasr_token_p(whisper_context* ctx, int i_seg, int i_tok) {
    if (!ctx)
        return 0.0f;
    return whisper_full_get_token_data(ctx, i_seg, i_tok).p;
}

CA_EXPORT int64_t crispasr_token_dtw_t(whisper_context* ctx, int i_segment, int i_token) {
    if (!ctx)
        return 0;
    return whisper_full_get_token_data(ctx, i_segment, i_token).t_dtw;
}

// =========================================================================
// Alternative-candidate tokens (`alt_n` knob, greedy decode only)
// =========================================================================
//
// Whisper's per-step softmax produces a full distribution over the vocab;
// `whisper_full_get_token_data` returns just the chosen token. When
// `wparams.alt_n > 0` (set via crispasr_params_set_alt_n), the decoder
// also stashes the top-N runner-up candidates so consumers can build
// tap-to-pick UIs for ambiguous proper nouns / technical jargon. Beam
// search is excluded (siblings are beam-conditional, not greedy alts).
CA_EXPORT void crispasr_params_set_alt_n(whisper_full_params* p, int n) {
    if (p)
        p->alt_n = n < 0 ? 0 : (n > 32 ? 32 : n); // sanity clamp; UI caps at 5
}

CA_EXPORT int crispasr_token_n_alts(whisper_context* ctx, int i_seg, int i_tok) {
    if (!ctx)
        return 0;
    return whisper_full_get_token_n_alts(ctx, i_seg, i_tok);
}

CA_EXPORT int32_t crispasr_token_alt_id(whisper_context* ctx, int i_seg, int i_tok, int i_alt) {
    if (!ctx)
        return 0;
    return (int32_t)whisper_full_get_token_alt_id(ctx, i_seg, i_tok, i_alt);
}

CA_EXPORT float crispasr_token_alt_p(whisper_context* ctx, int i_seg, int i_tok, int i_alt) {
    if (!ctx)
        return 0.0f;
    return whisper_full_get_token_alt_p(ctx, i_seg, i_tok, i_alt);
}

// Resolve alt token id to its display string via whisper's vocab. Writes
// into the caller's buffer; returns bytes written (excluding NUL), 0
// on empty / out-of-range, or -1 when the buffer is too small. Mirrors
// the registry-lookup ABI's "fill caller buffer" convention.
CA_EXPORT int crispasr_token_alt_text(whisper_context* ctx, int i_seg, int i_tok, int i_alt, char* out, int out_cap) {
    if (!ctx || !out || out_cap <= 0)
        return -1;
    const int n = whisper_full_get_token_n_alts(ctx, i_seg, i_tok);
    if (i_alt < 0 || i_alt >= n) {
        if (out_cap > 0)
            out[0] = '\0';
        return 0;
    }
    const whisper_token id = whisper_full_get_token_alt_id(ctx, i_seg, i_tok, i_alt);
    const char* t = whisper_token_to_str(ctx, id);
    if (!t) {
        out[0] = '\0';
        return 0;
    }
    const int len = (int)std::strlen(t);
    if (len + 1 > out_cap) {
        return -1;
    }
    std::memcpy(out, t, (size_t)len);
    out[len] = '\0';
    return len;
}

// =========================================================================
// Language detection
// =========================================================================
//
// Mel + encode + `whisper_lang_auto_detect`. Writes the ISO-639 code into
// `out_code` (e.g. "de") and returns the detected-language probability.
// Returns negative on error.

CA_EXPORT float crispasr_detect_language(whisper_context* ctx, const float* pcm, int n_samples, int n_threads,
                                         char* out_code, int out_cap) {
    if (!ctx || !pcm || n_samples <= 0 || !out_code || out_cap <= 0) {
        return -1.0f;
    }

    if (whisper_pcm_to_mel(ctx, pcm, n_samples, n_threads > 0 ? n_threads : 4) != 0) {
        return -2.0f;
    }

    // This runs the encoder, too.
    std::vector<float> probs(whisper_lang_max_id() + 1, 0.0f);
    const int lang_id = whisper_lang_auto_detect(ctx, 0, n_threads > 0 ? n_threads : 4, probs.data());
    if (lang_id < 0)
        return lang_id == -6 /* failed to encode */ ? -3.0f : -4.0f;

    const char* code = whisper_lang_str(lang_id);
    if (!code)
        return -5.0f;

    std::strncpy(out_code, code, out_cap - 1);
    out_code[out_cap - 1] = '\0';
    return probs[lang_id];
}

// =========================================================================
// VAD — run Silero or Euphon VAD-R on PCM, return [start_cs, end_cs] pairs
// =========================================================================
//
// `out_spans` is a malloc'd array of centisecond floats (2 per span). The
// caller must pass the pointer back to `crispasr_vad_free` when done. Returns
// the number of speech segments detected (>= 0), or a negative error.
//
//   -1  bad arguments
//   -2  model init failed
//   -3  VAD inference failed

CA_EXPORT int crispasr_vad_segments(const char* vad_model_path, const float* pcm, int n_samples, int sample_rate,
                                    float threshold, int min_speech_ms, int min_silence_ms, int n_threads, bool use_gpu,
                                    float** out_spans) {
    if (!vad_model_path || !pcm || n_samples <= 0 || !out_spans)
        return -1;
    *out_spans = nullptr;

    whisper_vad_context_params cparams = whisper_vad_default_context_params();
    cparams.n_threads = n_threads > 0 ? n_threads : 4;
    cparams.use_gpu = use_gpu;
    cparams.gpu_device = 0;

    whisper_vad_context* vctx = whisper_vad_init_from_file_with_params(vad_model_path, cparams);
    if (!vctx)
        return -2;

    whisper_vad_params vparams = whisper_vad_default_params();
    if (threshold > 0.0f)
        vparams.threshold = threshold;
    if (min_speech_ms > 0)
        vparams.min_speech_duration_ms = min_speech_ms;
    if (min_silence_ms > 0)
        vparams.min_silence_duration_ms = min_silence_ms;

    whisper_vad_segments* segs = whisper_vad_segments_from_samples(vctx, vparams, pcm, n_samples);
    if (!segs) {
        whisper_vad_free(vctx);
        return -3;
    }

    const int n = whisper_vad_segments_n_segments(segs);
    if (n > 0) {
        float* buf = (float*)std::malloc(sizeof(float) * 2 * n);
        if (!buf) {
            whisper_vad_free_segments(segs);
            whisper_vad_free(vctx);
            return -2;
        }
        for (int i = 0; i < n; ++i) {
            buf[2 * i + 0] = whisper_vad_segments_get_segment_t0(segs, i);
            buf[2 * i + 1] = whisper_vad_segments_get_segment_t1(segs, i);
        }
        *out_spans = buf;
    }

    whisper_vad_free_segments(segs);
    whisper_vad_free(vctx);
    // `sample_rate` parameter is accepted for API future-proofing even though
    // Silero VAD internally assumes 16 kHz — if we later add automatic
    // resampling here, callers don't have to change.
    (void)sample_rate;
    return n;
}

// Dispatcher-backed VAD slicing. Unlike crispasr_vad_segments above, this
// routes through crispasr_compute_vad_slices so GGUF VAD backends such as
// Whisper-VAD-EncDec, FireRedVAD, MarbleNet, and Euphon VAD-R use the same path as the CLI.
//
// `out_spans` is a malloc'd array of [start_s, end_s] float pairs. The caller
// must pass it to crispasr_vad_free. Returns the number of slices (>= 0), or a
// negative error.
//
//   -1  bad arguments
//   -2  allocation failed
//   -3  the VAD model could not be loaded or detection failed
//
// -3 exists because 0 and "the model never loaded" were the same answer.
// crispasr_compute_vad_slices takes an `out_load_failed` flag for exactly this
// reason — it was added after a failed VAD download was reported as success for
// years — and this wrapper was dropping it, so a missing or unreadable model
// returned 0 slices and every binding read that as "this audio has no speech".
// A caller cannot tell those apart from the outside, so the ABI has to.
CA_EXPORT int crispasr_vad_slices(const char* vad_model_path, const float* pcm, int n_samples, int sample_rate,
                                  float threshold, int min_speech_ms, int min_silence_ms, int speech_pad_ms,
                                  float max_chunk_duration_s, int n_threads, float** out_spans) {
    if (!vad_model_path || !*vad_model_path || !pcm || n_samples <= 0 || sample_rate <= 0 || !out_spans)
        return -1;
    *out_spans = nullptr;

    crispasr_vad_options opts;
    if (threshold > 0.0f) {
        opts.threshold = threshold;
        opts.threshold_explicit = true;
    }
    if (min_speech_ms > 0)
        opts.min_speech_duration_ms = min_speech_ms;
    if (min_silence_ms > 0)
        opts.min_silence_duration_ms = min_silence_ms;
    const int pad_ms = speech_pad_ms > 0 ? speech_pad_ms : 0;
    // Apply padding below for all dispatcher backends. Some implementations
    // (for example Whisper-VAD-EncDec) ignore opts.speech_pad_ms internally.
    opts.speech_pad_ms = 0;
    if (max_chunk_duration_s > 0.0f)
        opts.chunk_seconds = (int)std::ceil(max_chunk_duration_s);
    else
        opts.chunk_seconds = 0;
    if (n_threads > 0)
        opts.n_threads = n_threads;

    bool load_failed = false;
    std::vector<crispasr_audio_slice> slices =
        crispasr_compute_vad_slices(pcm, n_samples, sample_rate, vad_model_path, opts, &load_failed);
    if (load_failed)
        return -3; // distinct from 0 = detection succeeded, found no speech
    const int n = (int)slices.size();
    if (n == 0)
        return 0;

    float* buf = (float*)std::malloc(sizeof(float) * 2 * n);
    if (!buf)
        return -2;

    const float duration_s = (float)n_samples / (float)sample_rate;
    const float pad_s = (float)pad_ms / 1000.0f;
    for (int i = 0; i < n; ++i) {
        float start_s = (float)slices[i].t0_cs / 100.0f;
        float end_s = (float)slices[i].t1_cs / 100.0f;
        if (pad_s > 0.0f) {
            start_s = std::max(0.0f, start_s - pad_s);
            end_s = std::min(duration_s, end_s + pad_s);
        }
        buf[2 * i + 0] = start_s;
        buf[2 * i + 1] = end_s;
    }
    *out_spans = buf;
    return n;
}

CA_EXPORT void crispasr_vad_free(float* spans) {
    if (spans)
        std::free(spans);
}

// =========================================================================
// LCS chunk-boundary deduplication
// =========================================================================
//
// Public-API entry point for the NeMo-style LCS hypothesis stitcher used
// internally by the CLI's overlap-save chunking path. Exposed so bindings
// that drive `libcrispasr` chunk-by-chunk (Go cgo, Rust, Dart FFI, Python
// ctypes) can run the same dedup on their own per-chunk token streams
// without re-implementing the algorithm.
//
// Pure function over the input arrays — no state, no thread safety
// concerns. See `src/core/crispasr_lcs.h` for the algorithm itself; this
// is a 4-line C-ABI wrapper that does input validation + namespace
// stripping.

// =========================================================================
// AI-generated audio watermark
// =========================================================================
//
// Dispatches to AudioSeal (neural) if a model has been loaded via
// crispasr_watermark_load_model(), otherwise falls back to the built-in
// spread-spectrum watermark.

#include "../examples/cli/crispasr_voice_clone_policy.h"
#include "../examples/cli/crispasr_voice_provenance.h"
#include "core/crispasr_watermark.h"
#include "audioseal.h"

// Global AudioSeal context for C ABI callers.
static audioseal_ctx* g_audioseal_ctx = nullptr;

CA_EXPORT int crispasr_watermark_load_model(const char* gguf_path) {
    if (!gguf_path || !gguf_path[0])
        return -1;
    if (g_audioseal_ctx) {
        audioseal_free(g_audioseal_ctx);
        g_audioseal_ctx = nullptr;
    }
    auto params = audioseal_default_params();
    params.verbosity = 1;
    g_audioseal_ctx = audioseal_init_from_file(gguf_path, params);
    return g_audioseal_ctx ? 0 : -1;
}

CA_EXPORT float crispasr_watermark_detect(const float* pcm, int n_samples) {
    if (!pcm || n_samples <= 0)
        return 0.0f;
    if (g_audioseal_ctx) {
        int n_frames = 0;
        float* probs = audioseal_detect(g_audioseal_ctx, pcm, n_samples, &n_frames, nullptr);
        if (probs && n_frames > 0) {
            double avg = 0.0;
            for (int i = 0; i < n_frames; i++)
                avg += probs[i];
            avg /= (double)n_frames;
            free(probs);
            return (float)avg;
        }
        if (probs)
            free(probs);
    }
    // Selector, not the sign test directly — the CLI dispatch uses the same one
    // so both surfaces always report the same statistic (HARD RULE #6).
    return ::crispasr_watermark_detect_select(pcm, n_samples);
}

CA_EXPORT void crispasr_watermark_embed(float* pcm, int n_samples, float alpha) {
    if (!pcm || n_samples <= 0)
        return;
    if (g_audioseal_ctx) {
        float* watermarked = audioseal_embed(g_audioseal_ctx, pcm, n_samples, nullptr);
        if (watermarked) {
            memcpy(pcm, watermarked, (size_t)n_samples * sizeof(float));
            free(watermarked);
            return;
        }
    }
    // alpha <= 0 → the robust, band-limited default (see wm_params / #260). The
    // old 0.005 fallback was too faint to reliably detect on real speech, so it
    // did not robustly satisfy EU AI Act Art. 50 "detectable" marking.
    ::crispasr_watermark_embed_impl(pcm, n_samples, alpha > 0.0f ? alpha : -1.0f);
}

// C2PA (Content Credentials) signing of an in-memory audio CONTAINER (WAV/MP3
// bytes — not raw PCM). Exposes the CLI's provenance signing through the C ABI so
// wasm / bindings / server can sign too. Signs with the user cert/key (PEM file
// paths) when both are given, else the bundled self-signed default cert (baked
// in — works with no filesystem, incl. the browser). Returns malloc'd signed
// bytes (free with crispasr_c2pa_free) and sets *out_len, or NULL when C2PA is
// unavailable, the format can't embed a manifest (e.g. AAC/Opus), or signing
// fails. `format` is a C2PA MIME string, e.g. "audio/wav" or "audio/mpeg".
CA_EXPORT unsigned char* crispasr_c2pa_sign(const unsigned char* data, size_t len, const char* format,
                                            const char* cert_path, const char* key_path, size_t* out_len) {
    if (out_len)
        *out_len = 0;
    if (!data || len == 0 || !format || !*format)
        return nullptr;
    std::string buf(reinterpret_cast<const char*>(data), len);
    std::string cert = cert_path ? cert_path : "";
    std::string key = key_path ? key_path : "";
    if (!::crispasr_c2pa_sign_auto(buf, format, cert, key, std::string()))
        return nullptr;
    unsigned char* out = static_cast<unsigned char*>(malloc(buf.size()));
    if (!out)
        return nullptr;
    memcpy(out, buf.data(), buf.size());
    if (out_len)
        *out_len = buf.size();
    return out;
}

// Free a buffer returned by crispasr_c2pa_sign.
CA_EXPORT void crispasr_c2pa_free(unsigned char* p) {
    free(p);
}

// Wrap float32 mono PCM into a 16-bit WAV container that carries the AI-generated
// provenance metadata tag (a standard WAV LIST/INFO chunk: ISFT="CrispASR
// (AI-generated audio)" + ICMT notice). This is the interoperable, zero-cost
// provenance floor for consumers that only get raw PCM from synthesis (wasm /
// bindings): the INFO tag is a standard container field any tool can read,
// complementing the (always-on) inaudible watermark. Returns malloc'd WAV bytes
// (free with crispasr_c2pa_free) and sets *out_len, or NULL on bad input.
// Feed the result to crispasr_c2pa_sign() to additionally embed a C2PA manifest.
CA_EXPORT unsigned char* crispasr_pcm_to_wav(const float* pcm, int n_samples, int sample_rate, size_t* out_len) {
    if (out_len)
        *out_len = 0;
    if (!pcm || n_samples <= 0 || sample_rate <= 0)
        return nullptr;
    std::string wav = ::crispasr_make_wav_int16(pcm, n_samples, sample_rate);
    unsigned char* out = static_cast<unsigned char*>(malloc(wav.size()));
    if (!out)
        return nullptr;
    memcpy(out, wav.data(), wav.size());
    if (out_len)
        *out_len = wav.size();
    return out;
}

#include "core/crispasr_lcs.h"
#include "core/crispasr_env.h"
#include "core/vibevoice_transcript.h" // #300: shared with the CLI adapter

CA_EXPORT int crispasr_lcs_dedup_prefix_count(const int32_t* prev_tail_tokens, int n_prev, const int32_t* curr_tokens,
                                              int n_curr, int min_lcs_length) {
    if (!prev_tail_tokens || !curr_tokens || n_prev <= 0 || n_curr <= 0)
        return 0;
    std::vector<int32_t> prev(prev_tail_tokens, prev_tail_tokens + n_prev);
    std::vector<int32_t> curr(curr_tokens, curr_tokens + n_curr);
    const int min_l = min_lcs_length > 0 ? min_lcs_length : crispasr_lcs::kMinMergeSubsequenceLen;
    return crispasr_lcs::lcs_dedup_prefix_count(prev, curr, min_l);
}

// =========================================================================
// Streaming transcription
// =========================================================================
//
// Port of `examples/stream/stream.cpp`'s rolling-window approach, but
// packaged as a pure-C-ABI struct so Dart can drive it without spinning
// its own threads. Non-blocking: caller feeds PCM in chunks of any size,
// and each feed whose accumulation crosses `step_ms` runs a single
// `whisper_full` on the last `length_ms` of audio (plus a small `keep_ms`
// context carry-over) and returns the concatenated text.
//
// This is the same "sliding-window" trick the CLI uses. It is not true
// token-level streaming — it is chunked batch with context carry, which
// is what crispasr itself supports.

struct crispasr_stream {
    whisper_context* ctx = nullptr; // not owned
    int n_threads = 4;
    int step_ms = 3000;
    int length_ms = 10000;
    int keep_ms = 200;
    std::string language; // empty = auto
    bool translate = false;
    int audio_ctx = 0;

    int n_samples_step = 0; // cached from step_ms
    int n_samples_length = 0;
    int n_samples_keep = 0;

    std::vector<float> accum;   // samples fed since last decode
    std::vector<float> history; // last decoded window (for carry)

    // Last decode output, held here until caller pulls it with
    // `crispasr_stream_get_text`.
    std::string out_text;
    double out_t0_s = 0.0;
    double out_t1_s = 0.0;
    bool has_output = false;

    // Monotonic counter so callers can detect when output has been replaced
    // by a subsequent decode even if the text didn't visibly change.
    int64_t decode_counter = 0;

    double stream_time_s = 0.0; // total audio fed, in seconds
    // Utterance streams (kind 4): bytes of out_text that are committed and will not change; -1 = not tracked.
    int64_t committed_bytes = -1;

    // PLAN #62c — opaque kyutai_stt_stream*; when set, all crispasr_stream_*
    // functions route to the kyutai backend instead of whisper. Mutually
    // exclusive with `ctx`.
    // Stateful adapters own their backend state in these closures. Parent
    // model session must outlive the stream, as for the existing adapters.
    std::function<int(const float*, int, bool)> append;
    std::function<void()> release;
    bool finalized = false;
    void* kyutai_stream_state = nullptr;

    // PLAN #62c follow-on — opaque moonshine_streaming_stream*; same pattern.
    void* moonshine_streaming_state = nullptr;
#ifdef CRISPASR_HAS_ONNX
    moonshine_onnx_stream* moonshine_onnx_state = nullptr;
#endif

    // PLAN #7 — opaque voxtral4b_stream*; native incremental encoder + LLM
    // decode-on-flush. Mutually exclusive with `ctx`.
    void* voxtral4b_stream_state = nullptr;

    // Issue #426 — native VibeVoice-ASR-Streaming decoder state. The public
    // stream ABI uses 16 kHz PCM, so this wrapper also owns the exact 3:2
    // resampler phase across feed boundaries.
    void* vibevoice_stream_state = nullptr;
    int64_t vibevoice_input_count = 0;
    int64_t vibevoice_output_count = 0;
    float vibevoice_last_sample = 0.0f;
    bool vibevoice_has_last_sample = false;
};

#ifdef CA_HAVE_VOXTRAL4B
// Voxtral returns consuming text deltas, unlike the common cumulative API.
static int crispasr_voxtral_collect(crispasr_stream* s) {
    char delta[4096];
    int n;
    bool changed = false;
    while ((n = voxtral4b_stream_get_text((voxtral4b_stream*)s->voxtral4b_stream_state, delta, sizeof(delta),
                                          &s->out_t0_s, &s->out_t1_s, nullptr)) > 0) {
        s->out_text += delta;
        changed = true;
    }
    if (n < 0)
        return n;
    if (changed) {
        s->has_output = true;
        ++s->decode_counter;
    }
    return changed ? 1 : 0;
}
#endif

CA_EXPORT crispasr_stream* crispasr_stream_open(whisper_context* ctx, int n_threads, int step_ms, int length_ms,
                                                int keep_ms, const char* language, int translate) {
    if (!ctx)
        return nullptr;
    auto* s = new crispasr_stream();
    s->ctx = ctx;
    s->n_threads = n_threads > 0 ? n_threads : 4;
    s->step_ms = step_ms > 0 ? step_ms : 3000;
    s->length_ms = length_ms > 0 ? length_ms : 10000;
    s->keep_ms = keep_ms >= 0 ? keep_ms : 200;
    s->translate = translate != 0;
    if (language && language[0] != '\0')
        s->language = language;

    constexpr int kSampleRate = 16000;
    s->n_samples_step = (int)(1e-3 * s->step_ms * kSampleRate);
    s->n_samples_length = (int)(1e-3 * s->length_ms * kSampleRate);
    s->n_samples_keep = (int)(1e-3 * s->keep_ms * kSampleRate);
    return s;
}

CA_EXPORT void crispasr_stream_close(crispasr_stream* s) {
    if (!s)
        return;
#if __has_include("kyutai_stt.h")
    if (s->kyutai_stream_state) {
        kyutai_stt_stream_close((kyutai_stt_stream*)s->kyutai_stream_state);
        s->kyutai_stream_state = nullptr;
    }
#endif
#if __has_include("moonshine_streaming.h")
#ifdef CRISPASR_HAS_ONNX
    if (s->moonshine_onnx_state)
        moonshine_onnx_stream_close(s->moonshine_onnx_state);
#endif
    if (s->moonshine_streaming_state) {
        moonshine_streaming_stream_close((moonshine_streaming_stream*)s->moonshine_streaming_state);
        s->moonshine_streaming_state = nullptr;
    }
#endif
#if __has_include("voxtral4b.h")
    if (s->voxtral4b_stream_state) {
        voxtral4b_stream_close((voxtral4b_stream*)s->voxtral4b_stream_state);
        s->voxtral4b_stream_state = nullptr;
    }
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_stream_state) {
        vibevoice_stream_free((vibevoice_stream*)s->vibevoice_stream_state);
        s->vibevoice_stream_state = nullptr;
    }
#endif
    if (s->release)
        s->release();
    delete s;
}

#ifdef CA_HAVE_VIBEVOICE
static std::vector<float> crispasr_vibevoice_stream_resample(crispasr_stream* s, const float* pcm, int n_samples,
                                                             bool flush) {
    const int64_t old_total = s->vibevoice_input_count;
    const int64_t new_total = old_total + n_samples;
    const int64_t base = old_total - (s->vibevoice_has_last_sample ? 1 : 0);
    std::vector<float> src;
    src.reserve((size_t)n_samples + 1);
    if (s->vibevoice_has_last_sample)
        src.push_back(s->vibevoice_last_sample);
    if (pcm && n_samples > 0)
        src.insert(src.end(), pcm, pcm + n_samples);

    std::vector<float> out;
    while (true) {
        const int64_t pos_num = s->vibevoice_output_count * 2; // source position / 3
        const int64_t i0 = pos_num / 3;
        const int frac_num = (int)(pos_num % 3);
        if ((!flush && i0 + 1 >= new_total) || (flush && i0 >= new_total) || i0 < base)
            break;
        const size_t local0 = (size_t)(i0 - base);
        if (local0 >= src.size())
            break;
        const float a = src[local0];
        const float b = local0 + 1 < src.size() ? src[local0 + 1] : a;
        out.push_back(a + (b - a) * ((float)frac_num / 3.0f));
        ++s->vibevoice_output_count;
    }
    s->vibevoice_input_count = new_total;
    if (n_samples > 0) {
        s->vibevoice_last_sample = pcm[n_samples - 1];
        s->vibevoice_has_last_sample = true;
    }
    return out;
}

static void crispasr_vibevoice_stream_text(const char* chunk, void* user) {
    auto* s = static_cast<crispasr_stream*>(user);
    if (chunk)
        s->out_text += chunk;
    s->out_t0_s = 0.0;
    s->out_t1_s = (double)s->vibevoice_input_count / 16000.0;
    s->has_output = true;
    ++s->decode_counter;
}
#endif

static int crispasr_stream_run_decode(crispasr_stream* s) {
    // Assemble the decode window: tail of `history` (length `n_samples_take`)
    // + all of `accum`.
    const int n_new = (int)s->accum.size();
    const int n_take = std::min((int)s->history.size(), std::max(0, s->n_samples_keep + s->n_samples_length - n_new));

    std::vector<float> pcm;
    pcm.reserve(n_take + n_new);
    if (n_take > 0) {
        const size_t start = s->history.size() - (size_t)n_take;
        pcm.insert(pcm.end(), s->history.begin() + start, s->history.end());
    }
    pcm.insert(pcm.end(), s->accum.begin(), s->accum.end());

    whisper_full_params wparams = whisper_full_default_params(CRISPASR_SAMPLING_GREEDY);
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_timestamps = false;
    wparams.print_special = false;
    wparams.single_segment = true; // mirror stream.cpp non-VAD path
    wparams.no_timestamps = false;
    wparams.translate = s->translate;
    wparams.n_threads = s->n_threads;
    wparams.language = s->language.empty() ? nullptr : s->language.c_str();
    wparams.detect_language = s->language.empty();
    wparams.no_context = true;

    // Strided audio context for streaming: bound encoder evaluation context to
    // the active sliding window instead of padding every step to 30s (1500 frames).
    // Gated by CRISPASR_WHISPER_STREAM_AUDIO_CTX or crispasr_session_set_audio_ctx:
    //   0 = default: full 1500 padding (100% baseline parity)
    //   1 = adaptive context bounded to sliding window
    //  >1 = explicit fixed context size (e.g. 1024 for 33% speedup)
    static const int stream_audio_ctx_gate = []() {
        const char* e = getenv("CRISPASR_WHISPER_STREAM_AUDIO_CTX");
        return e ? atoi(e) : 0;
    }();
    const int effective_audio_ctx = (s->audio_ctx > 0) ? s->audio_ctx : stream_audio_ctx_gate;
    if (effective_audio_ctx != 0 && !pcm.empty()) {
        if (effective_audio_ctx > 1) {
            wparams.audio_ctx = std::min(1500, effective_audio_ctx);
        } else {
            const int enc_frames = (int)((pcm.size() + 319) / 320);
            const int enc_ctx = std::min(1500, std::max(64, ((enc_frames + 31) / 32) * 32));
            wparams.audio_ctx = enc_ctx;
        }
    }

    if (whisper_full(s->ctx, wparams, pcm.data(), (int)pcm.size()) != 0) {
        return -1;
    }

    // Concatenate all segments produced by this decode.
    const int n_seg = whisper_full_n_segments(s->ctx);
    std::string text;
    double t0_s = 1e18;
    double t1_s = 0.0;
    for (int i = 0; i < n_seg; ++i) {
        const char* segtext = whisper_full_get_segment_text(s->ctx, i);
        if (segtext)
            text += segtext;

        const double t0 = whisper_full_get_segment_t0(s->ctx, i) / 100.0;
        const double t1 = whisper_full_get_segment_t1(s->ctx, i) / 100.0;
        if (t0 < t0_s)
            t0_s = t0;
        if (t1 > t1_s)
            t1_s = t1;
    }
    if (n_seg == 0) {
        t0_s = 0.0;
        t1_s = 0.0;
    }

    // Re-base timestamps onto absolute stream time: the last sample fed
    // sits at `stream_time_s`; the start of the decode window sits
    // `pcm.size() / 16000` seconds before that.
    const double win_end_abs = s->stream_time_s;
    const double win_start_abs = win_end_abs - (double)pcm.size() / 16000.0;
    s->out_text = std::move(text);
    s->out_t0_s = win_start_abs + t0_s;
    s->out_t1_s = win_start_abs + t1_s;
    s->has_output = true;
    s->decode_counter += 1;

    // Keep the last ~`length_ms + keep_ms` of audio as history so the next
    // decode can carry context. Anything older is dropped.
    s->history = pcm;
    const int max_hist = s->n_samples_length + s->n_samples_keep;
    if ((int)s->history.size() > max_hist) {
        s->history.erase(s->history.begin(), s->history.begin() + ((int)s->history.size() - max_hist));
    }
    s->accum.clear();
    return 0;
}

CA_EXPORT int crispasr_stream_feed(crispasr_stream* s, const float* pcm, int n_samples) {
    if (!s || !pcm || n_samples <= 0 || s->finalized)
        return -1;
    if (s->append) {
        s->stream_time_s += (double)n_samples / 16000.0;
        return s->append(pcm, n_samples, false);
    }
#if __has_include("kyutai_stt.h")
    if (s->kyutai_stream_state) {
        return kyutai_stt_stream_feed((kyutai_stt_stream*)s->kyutai_stream_state, pcm, n_samples);
    }
#endif
#if __has_include("moonshine_streaming.h")
#ifdef CRISPASR_HAS_ONNX
    if (s->moonshine_onnx_state)
        return moonshine_onnx_stream_feed(s->moonshine_onnx_state, pcm, n_samples);
#endif
    if (s->moonshine_streaming_state) {
        return moonshine_streaming_stream_feed((moonshine_streaming_stream*)s->moonshine_streaming_state, pcm,
                                               n_samples);
    }
#endif
#if __has_include("voxtral4b.h")
    if (s->voxtral4b_stream_state) {
        const int rc = voxtral4b_stream_feed((voxtral4b_stream*)s->voxtral4b_stream_state, pcm, n_samples);
        // The backend reports successful processing as 0 even when its
        // live decoder produced text. The common API reports output ready.
        return rc < 0 ? rc : crispasr_voxtral_collect(s);
    }
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_stream_state) {
        std::vector<float> pcm24 = crispasr_vibevoice_stream_resample(s, pcm, n_samples, false);
        const int rc = vibevoice_stream_feed((vibevoice_stream*)s->vibevoice_stream_state, pcm24.data(),
                                             (int)pcm24.size(), false, crispasr_vibevoice_stream_text, s);
        return rc > 0 ? 1 : rc;
    }
#endif
    s->accum.insert(s->accum.end(), pcm, pcm + n_samples);
    s->stream_time_s += (double)n_samples / 16000.0;

    if ((int)s->accum.size() < s->n_samples_step) {
        return 0; // still buffering
    }

    if (crispasr_stream_run_decode(s) != 0)
        return -2;
    return 1; // new output ready
}

CA_EXPORT int crispasr_stream_get_text(crispasr_stream* s, char* out_text, int out_cap, double* out_t0_s,
                                       double* out_t1_s, int64_t* out_counter) {
    if (!s || !out_text || out_cap <= 0)
        return -1;
#if __has_include("kyutai_stt.h")
    if (s->kyutai_stream_state) {
        return kyutai_stt_stream_get_text((kyutai_stt_stream*)s->kyutai_stream_state, out_text, out_cap, out_t0_s,
                                          out_t1_s, out_counter);
    }
#endif
#if __has_include("moonshine_streaming.h")
#ifdef CRISPASR_HAS_ONNX
    if (s->moonshine_onnx_state)
        return moonshine_onnx_stream_get_text(s->moonshine_onnx_state, out_text, out_cap, out_t0_s, out_t1_s,
                                              out_counter);
#endif
    if (s->moonshine_streaming_state) {
        return moonshine_streaming_stream_get_text((moonshine_streaming_stream*)s->moonshine_streaming_state, out_text,
                                                   out_cap, out_t0_s, out_t1_s, out_counter);
    }
#endif
#if __has_include("voxtral4b.h")
    if (s->voxtral4b_stream_state) {
        // Collect asynchronous decoder output too; reads stay non-consuming
        // at the common ABI, so clients can retry with a larger buffer.
        if (crispasr_voxtral_collect(s) < 0)
            return -2;
    }
#endif
    if (!s->has_output) {
        out_text[0] = '\0';
        if (out_t0_s)
            *out_t0_s = 0.0;
        if (out_t1_s)
            *out_t1_s = 0.0;
        if (out_counter)
            *out_counter = 0;
        return 0;
    }
    std::strncpy(out_text, s->out_text.c_str(), out_cap - 1);
    out_text[out_cap - 1] = '\0';
    if (out_t0_s)
        *out_t0_s = s->out_t0_s;
    if (out_t1_s)
        *out_t1_s = s->out_t1_s;
    if (out_counter)
        *out_counter = s->decode_counter;
    return (int)s->out_text.size();
}

// Bytes at the start of the text from crispasr_stream_get_text that are committed and will
// not change any more (utterance streams, kind 4); the rest is the current partial.
// -1 when the stream does not distinguish committed from partial text.
CA_EXPORT int64_t crispasr_stream_get_committed_bytes(crispasr_stream* s) {
    return s ? s->committed_bytes : -1;
}

/// Force a decode on whatever audio is currently buffered, regardless of
/// whether we hit the step threshold. Useful when the caller knows the
/// audio has ended and wants a final flush.
CA_EXPORT int crispasr_stream_flush(crispasr_stream* s) {
    if (!s)
        return -1;
    if (s->append) {
        if (s->finalized)
            return 0;
        const int rc = s->append(nullptr, 0, true);
        if (rc >= 0)
            s->finalized = true;
        return rc;
    }
#if __has_include("kyutai_stt.h")
    if (s->kyutai_stream_state) {
        return kyutai_stt_stream_flush((kyutai_stt_stream*)s->kyutai_stream_state);
    }
#endif
#if __has_include("moonshine_streaming.h")
#ifdef CRISPASR_HAS_ONNX
    if (s->moonshine_onnx_state)
        return moonshine_onnx_stream_flush(s->moonshine_onnx_state);
#endif
    if (s->moonshine_streaming_state) {
        return moonshine_streaming_stream_flush((moonshine_streaming_stream*)s->moonshine_streaming_state);
    }
#endif
#if __has_include("voxtral4b.h")
    if (s->voxtral4b_stream_state) {
        const int rc = voxtral4b_stream_flush((voxtral4b_stream*)s->voxtral4b_stream_state);
        return rc < 0 ? rc : crispasr_voxtral_collect(s);
    }
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_stream_state) {
        std::vector<float> tail = crispasr_vibevoice_stream_resample(s, nullptr, 0, true);
        const int rc = vibevoice_stream_feed((vibevoice_stream*)s->vibevoice_stream_state, tail.data(),
                                             (int)tail.size(), true, crispasr_vibevoice_stream_text, s);
        return rc > 0 ? 1 : rc;
    }
#endif
    if (s->accum.empty())
        return 0;
    return crispasr_stream_run_decode(s) == 0 ? 1 : -2;
}

// PLAN #7 phase 3 — voxtral4b live-captions toggle on a unified stream.
// Forwards to voxtral4b_stream_set_live_decode if the underlying stream is
// voxtral4b; no-op for other backends. Set BEFORE the first feed for
// clean semantics. Idempotent.
CA_EXPORT void crispasr_stream_set_live_decode(crispasr_stream* s, int enabled) {
    if (!s)
        return;
#if __has_include("voxtral4b.h")
    if (s->voxtral4b_stream_state) {
        voxtral4b_stream_set_live_decode((voxtral4b_stream*)s->voxtral4b_stream_state, enabled);
    }
#endif
    (void)enabled; // silence unused-warning when no streaming-capable backend is built in
}

// =========================================================================
// Parakeet (nvidia/parakeet-tdt-0.6b-v3) — C-ABI wrappers for Dart
// =========================================================================
//
// Parakeet's C API already has clean C linkage (see parakeet.h), but Dart
// FFI can't deal with the returned `parakeet_result *` whose fields
// include `parakeet_token_data[]` and `parakeet_word_data[]` by value.
// These helpers wrap the handful of calls Dart needs: open / free,
// transcribe → opaque result handle, iterate words with scalar getters.

#ifdef CA_HAVE_PARAKEET

CA_EXPORT parakeet_context* crispasr_parakeet_init(const char* model_path, int n_threads, int use_flash) {
    if (!model_path)
        return nullptr;
    parakeet_context_params p = parakeet_context_default_params();
    p.n_threads = n_threads > 0 ? n_threads : 4;
    p.use_flash = use_flash != 0;
    p.verbosity = 0;
    return parakeet_init_from_file(model_path, p);
}

CA_EXPORT void crispasr_parakeet_free(parakeet_context* ctx) {
    if (ctx)
        parakeet_free(ctx);
}

CA_EXPORT parakeet_result* crispasr_parakeet_transcribe(parakeet_context* ctx, const float* pcm, int n_samples,
                                                        int64_t t_offset_cs) {
    if (!ctx || !pcm || n_samples <= 0)
        return nullptr;
    return parakeet_transcribe_ex(ctx, pcm, n_samples, t_offset_cs);
}

CA_EXPORT const char* crispasr_parakeet_result_text(parakeet_result* r) {
    return (r && r->text) ? r->text : "";
}

CA_EXPORT int crispasr_parakeet_result_n_words(parakeet_result* r) {
    return r ? r->n_words : 0;
}
CA_EXPORT const char* crispasr_parakeet_result_word_text(parakeet_result* r, int i) {
    if (!r || i < 0 || i >= r->n_words)
        return "";
    return r->words[i].text;
}
CA_EXPORT int64_t crispasr_parakeet_result_word_t0(parakeet_result* r, int i) {
    return (r && i >= 0 && i < r->n_words) ? r->words[i].t0 : 0;
}
CA_EXPORT int64_t crispasr_parakeet_result_word_t1(parakeet_result* r, int i) {
    return (r && i >= 0 && i < r->n_words) ? r->words[i].t1 : 0;
}

CA_EXPORT int crispasr_parakeet_result_n_tokens(parakeet_result* r) {
    return r ? r->n_tokens : 0;
}
CA_EXPORT const char* crispasr_parakeet_result_token_text(parakeet_result* r, int i) {
    if (!r || i < 0 || i >= r->n_tokens)
        return "";
    return r->tokens[i].text;
}
CA_EXPORT int64_t crispasr_parakeet_result_token_t0(parakeet_result* r, int i) {
    return (r && i >= 0 && i < r->n_tokens) ? r->tokens[i].t0 : 0;
}
CA_EXPORT int64_t crispasr_parakeet_result_token_t1(parakeet_result* r, int i) {
    return (r && i >= 0 && i < r->n_tokens) ? r->tokens[i].t1 : 0;
}
CA_EXPORT float crispasr_parakeet_result_token_p(parakeet_result* r, int i) {
    return (r && i >= 0 && i < r->n_tokens) ? r->tokens[i].p : 0.0f;
}

CA_EXPORT void crispasr_parakeet_result_free(parakeet_result* r) {
    if (r)
        parakeet_result_free(r);
}

#endif // CA_HAVE_PARAKEET

#ifdef CA_HAVE_NEMOTRON

// Forward decl — the lazy dynamic-plugin loader is defined further down (next
// to the session-open TLS state). Direct C-ABI inits that take their own
// use_gpu flag must load GPU plugins too (multi-surface dispatch: the unified
// session path is not the only GPU entry point). Defined once via call_once.
static void ensure_dynamic_backends_loaded();

CA_EXPORT nemotron_context* crispasr_nemotron_init(const char* model_path, int n_threads, int use_gpu) {
    if (!model_path)
        return nullptr;
    ensure_dynamic_backends_loaded();
    nemotron_context_params p = nemotron_context_default_params();
    p.n_threads = n_threads > 0 ? n_threads : 4;
    p.use_gpu = use_gpu != 0;
    p.verbosity = 0;
    return nemotron_init_from_file(model_path, p);
}

CA_EXPORT void crispasr_nemotron_free(nemotron_context* ctx) {
    if (ctx)
        nemotron_free(ctx);
}

CA_EXPORT nemotron_result* crispasr_nemotron_transcribe(nemotron_context* ctx, const float* pcm, int n_samples,
                                                        int64_t t_offset_cs) {
    if (!ctx || !pcm || n_samples <= 0)
        return nullptr;
    return nemotron_transcribe_ex(ctx, pcm, n_samples, t_offset_cs);
}

#endif // CA_HAVE_NEMOTRON

// =========================================================================
// Backend auto-detection from GGUF metadata
// =========================================================================
//
// Reads `general.architecture` from a GGUF file and returns one of the
// backend names used by CrispASR ("whisper" / "parakeet" / "canary" /
// "qwen3" / ...). Returns an empty string if the file is unreadable or
// the architecture is unknown.

#include "ggml.h"
// ggml_backend_load_all() lives here; include it explicitly rather than relying
// on the transitive include via wav2vec2-ggml.h (which is behind __has_include).
#include "ggml-backend.h"
#include "gguf.h"

// #433: EVERY backend that can open this file, newline-separated, primary
// first. detect_backend() is 1:1 and that is not always the whole truth — a
// voxcpm2 GGUF opens both as voxcpm2-tts and as voxcpm2-vae (same loader,
// vae_only flag, no separate model in the registry), and a caller had no way to
// discover the second. See core_arch::alternates().
//
// Returns the number of bytes written, or a negative code matching
// crispasr_detect_backend_from_gguf. A buffer too small is -5, NOT a truncated
// list: a silently cut list would name fewer backends than exist, which is the
// failure this function was added to remove.
CA_EXPORT int crispasr_detect_backends_from_gguf(const char* path, char* out, int out_cap) {
    if (!path || !out || out_cap <= 0)
        return -1;
    out[0] = '\0';

    gguf_init_params p = {/*no_alloc*/ true, /*ctx*/ nullptr};
    gguf_context* gctx = gguf_init_from_file(path, p);
    if (!gctx)
        return -2;
    const int key_id = gguf_find_key(gctx, "general.architecture");
    if (key_id < 0) {
        gguf_free(gctx);
        return -3;
    }
    // GGUF getters assert on a mismatched type; malformed model metadata
    // must return an error rather than abort the process hosting the C ABI.
    if (gguf_get_kv_type(gctx, key_id) != GGUF_TYPE_STRING) {
        gguf_free(gctx);
        return -4;
    }
    const char* arch = gguf_get_val_str(gctx, key_id);
    if (!arch) {
        gguf_free(gctx);
        return -4;
    }
    if (core_parakeet_gguf::reject_external(gctx, path)) {
        gguf_free(gctx);
        return 0;
    }
    std::vector<std::string> names = core_arch::backends_for_arch(arch);
    if (!names.empty() && names.front() == "parakeet" && core_parakeet_gguf::compatible_ctc(gctx))
        names = {"fastconformer-ctc"};
    gguf_free(gctx);

    std::string joined;
    for (size_t i = 0; i < names.size(); i++) {
        if (i)
            joined += '\n';
        joined += names[i];
    }
    if ((int)joined.size() + 1 > out_cap)
        return -5;
    std::memcpy(out, joined.c_str(), joined.size() + 1);
    return (int)joined.size();
}

CA_EXPORT int crispasr_detect_backend_from_gguf(const char* path, char* out_name, int out_cap) {
    if (!path || !out_name || out_cap <= 0)
        return -1;
    out_name[0] = '\0';

    gguf_init_params p = {/*no_alloc*/ true, /*ctx*/ nullptr};
    gguf_context* gctx = gguf_init_from_file(path, p);
    if (!gctx)
        return -2;

    const int key_id = gguf_find_key(gctx, "general.architecture");
    if (key_id < 0) {
        gguf_free(gctx);
        return -3;
    }
    // GGUF getters assert on a mismatched type; malformed model metadata
    // must return an error rather than abort the process hosting the C ABI.
    if (gguf_get_kv_type(gctx, key_id) != GGUF_TYPE_STRING) {
        gguf_free(gctx);
        return -4;
    }
    const char* arch = gguf_get_val_str(gctx, key_id);
    if (!arch) {
        gguf_free(gctx);
        return -4;
    }

    // Map known architecture strings to CrispASR backend names.
    //
    // The table is SHARED with the CLI's own detector (src/core/arch_backend_map.h).
    // Issue #335: the two used to be independent copies that had drifted by 113
    // architecture strings — e.g. every granite-speech GGUF carries
    // `general.architecture = "granite_speech"` (underscore, what the converter
    // writes) while this copy only knew the hyphen spelling, so the CLI opened
    // the model via its filename pass and every binding got a NULL session.
    const char* backend = core_arch::backend_for_arch(arch);
    if (core_parakeet_gguf::reject_external(gctx, path)) {
        gguf_free(gctx);
        return 0;
    }
    if (std::strcmp(backend, "parakeet") == 0 && core_parakeet_gguf::compatible_ctc(gctx))
        backend = "fastconformer-ctc";

    const size_t backend_size = std::strlen(backend);
    if (backend_size + 1 > (size_t)out_cap) {
        gguf_free(gctx);
        return -5;
    }
    std::memcpy(out_name, backend, backend_size + 1);
    gguf_free(gctx);
    return (int)backend_size;
}

// =========================================================================
// Unified session API — one entry point for every backend
// =========================================================================
//
// Callers (Dart, Python, Rust) open a GGUF, we auto-detect the backend
// from its `general.architecture` metadata, construct the right native
// context internally, and expose a common segment/word/token surface.
// No caller code needs to know which backend a given model uses.
//
// Internally a `crispasr_session` owns exactly one of the per-backend
// contexts — we route every call to the matching per-backend wrapper.
// Adding a backend to the unified API is therefore the same three steps
// as adding it to the per-backend API, plus one more: a case in the big
// switch statement in `crispasr_session_open_explicit`.

// ─────────────────────────────────────────────────────────────────────
// Open-time params (CrispASR 0.6.1). The previous open ABI took only
// `(model_path, backend, n_threads)`; backend-specific knobs like
// `use_gpu` were either compile-time (CMake flags) or default-true.
// To let host apps toggle at runtime we now thread two extra flags
// through `crispasr_session_open_explicit` via thread-local storage:
// the new `crispasr_session_open_with_params` export sets them
// before delegating, then resets them on the way out.
//
// Why thread-locals instead of an explicit parameter? `open_explicit`
// is the central choke-point used by the auto-detect path
// (`crispasr_session_open` → detect → open_explicit) and by every
// language binding. Adding a 4th positional arg would break those
// callers; appending another ABI is its own risk. A thread-local pair
// lets the new export set defaults for its own call without disturbing
// the existing API surface, and the helpers below ensure the values
// reset to their static defaults afterwards.
//
// `use_gpu` defaults to true so unmodified callers behave like
// pre-0.6.1 builds (which always passed GPU-on params). `verbosity`
// defaults to 0 (silent) for the same reason.
//
// `flash_attn` and `n_gpu_layers` (added in 0.6.2) follow the same
// pattern. Today only the whisper backend's `whisper_context_params`
// has a native `flash_attn` field; other backends accept the toggle
// but their compute graphs don't yet branch on it (a per-backend
// kernel-level commit lands those incrementally). `n_gpu_layers`
// is reserved for backends with a llama.cpp-style layer-offload
// concept (orpheus / voxtral / qwen3 / granite LLM); -1 means
// "as many as possible", 0 = CPU-only inference.
// ─────────────────────────────────────────────────────────────────────
static thread_local bool g_open_use_gpu_tls = true;
static thread_local int g_open_verbosity_tls = 0;
static thread_local bool g_open_flash_attn_tls = true;
static thread_local int g_open_n_gpu_layers_tls = -1;
static thread_local float g_open_temperature_tls = 0.0f;
static thread_local uint64_t g_open_seed_tls = 0;

// CLI entry points load dynamic GGML plugins during startup, but direct C ABI
// consumers (Python, Dart, Rust, Go) have no CLI main(). Load them lazily on
// the first session open, including CPU-only callers, once across threads.
static std::once_flag g_dynamic_backends_once;

static void ensure_dynamic_backends_loaded() {
    std::call_once(g_dynamic_backends_once, []() {
    // ggml defaults to the process executable directory and cwd. For an
    // embedded library those belong to Python/Dart/etc., not our package.
    // Use a private data address to identify this module without PLT or
    // symbol-interposition ambiguity; retain ggml's normal search afterward.
#if defined(GGML_BACKEND_DL)
        std::filesystem::path module_path;
#if defined(_WIN32)
        HMODULE module = nullptr;
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCWSTR>(&g_dynamic_backends_once), &module)) {
            std::vector<wchar_t> path(32768);
            DWORD length = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
            if (length > 0 && length < path.size()) {
                module_path = std::filesystem::path(std::wstring(path.data(), length));
            }
        }
#elif defined(__unix__) || defined(__APPLE__)
        Dl_info info{};
        if (dladdr(&g_dynamic_backends_once, &info) != 0 && info.dli_fname) {
            module_path = info.dli_fname;
        }
#endif
        if (!module_path.empty() && module_path.has_parent_path()) {
            // C++20 uses char8_t here; ggml takes UTF-8 bytes as char in
            // both C++17 and C++20. Reading the object representation is safe.
            const auto utf8_directory = module_path.parent_path().u8string();
            const std::string directory(reinterpret_cast<const char*>(utf8_directory.data()), utf8_directory.size());
            ggml_backend_load_all_from_path(directory.c_str());
        }
#endif
        ggml_backend_load_all();
    });
}

// Defined ahead of crispasr_session so the session can hold its own
// streamed-segment polling buffer (see the Dart FFI polling API below).
struct crispasr_session_seg {
    std::string text;
    int64_t t0 = 0; // centiseconds absolute
    int64_t t1 = 0;
    // Native per-segment speaker label, "(Speaker N) " form, or empty when the
    // backend produced none — the same field the CLI adapters populate
    // (crispasr_segment::speaker) and the same string the CLI prefixes into
    // text/srt/vtt output. Read via crispasr_session_result_segment_speaker().
    // #300: added so a backend that natively diarizes can say so through the
    // session ABI; before this the bindings had no way to express it, so
    // vibevoice's speaker turns were only reachable as raw JSON inside `text`.
    std::string speaker;
    // Whisper's per-segment probability that the segment is non-speech (the
    // <|nospeech|> token posterior). Only the whisper branch populates it;
    // every other backend leaves the -1.0 sentinel ("no signal", never a
    // real [0,1] probability) so a consumer can tell "unavailable" apart
    // from a genuine low no-speech probability.
    float no_speech_prob = -1.0f;
    struct word_alt {
        std::string text;
        float p = 0.0f;
    };
    struct word {
        std::string text;
        int64_t t0 = 0; // centiseconds absolute
        int64_t t1 = 0;
        float p = 1.0f;
        // Top-N alternative candidates for the first content token of
        // this word (whisper greedy decode only, when alt_n > 0).
        // Empty when alts weren't captured or the backend doesn't
        // produce them. Ordered descending by p.
        std::vector<word_alt> alts;
    };
    std::vector<word> words;
    struct token {
        std::string text;
        int64_t t0 = -1; // native centiseconds; -1 means unavailable
        int64_t t1 = -1;
        float p = -1.0f;
        std::vector<word_alt> alts;
    };
    std::vector<token> tokens;
};

struct crispasr_session {
    std::string backend; // "whisper", "parakeet", ...
    std::string model_path;
    int n_threads = 4;
    bool use_gpu = true; // plumbed to backend init (issue: firered-asr use_gpu)

    // Sample rate of the PCM the caller is about to pass to transcribe.
    // Set via crispasr_session_set_pcm_sample_rate() so backends that
    // normally resample from 16 kHz can skip the step when the audio is
    // already at their native rate.  Defaults to 16000 for back-compat.
    int pcm_sample_rate = 16000;

    int tts_pad_silence_ms = 0;

    // Last synthesize error — populated by synthesize_raw_impl when it
    // returns nullptr so callers can surface a meaningful reason instead
    // of the generic "no audio produced". Cleared on every synthesize call.
    std::string last_synth_error;

    // Marking-responsibility attestation. TTS/S2S output is watermarked by
    // DEFAULT on every ABI path (crispasr_session_synthesize / _streaming /
    // speech_to_speech), matching the CLI/server. The only way to obtain UNMARKED
    // PCM is crispasr_session_synthesize_raw, which is hard-refused unless the
    // integrator first attests via crispasr_session_accept_marking_responsibility()
    // — affirming they take on the AI-content marking/disclosure duty (they are
    // the provider/deployer). Mirrors the CLI --accept-marking-responsibility gate.
    bool marking_responsibility_accepted = false;
    std::string marking_attestation;

    // True once crispasr_session_set_voice() has been given a reference WAV,
    // i.e. this session clones a real person's voice. The CLI and server both
    // treat that as the trigger for the spoken AI-disclosure (EU AI Act
    // Art. 50(4), which the Commission's guidance says needs a visible or
    // AUDIBLE label — a machine-readable watermark alone does not satisfy it).
    // The ABI cannot prepend that disclosure safely for the caller (see
    // crispasr_session_get_disclaimer_pcm), so instead it records the fact,
    // warns once, and hands the caller the disclaimer to prepend themselves.
    bool voice_is_clone = false;
    // Whose voice the current voice is, as DECLARED by its pack or bank entry,
    // and the integrator's override. Independent of voice_is_clone: a preset
    // that is a real person owes the Art. 50(4) disclosure without owing the
    // consent attestation. See crispasr_speaker_identity.h.
    crispasr_voice::SpeakerIdentity voice_pack_identity = crispasr_voice::SpeakerIdentity::Unknown;
    crispasr_voice::SpeakerIdentity speaker_identity_override = crispasr_voice::SpeakerIdentity::Unknown;
    std::string voice_path;
    std::filesystem::path last_voice_samples_tmp_wav;
    // Cached disclosure PCM. The disclaimer is a fixed sentence per language in the session's
    // neutral voice, so it is identical for every clip — but the documented
    // recipe (fetch -> set_voice -> synthesize -> prepend) is per-clip, which
    // without this would charge a full TTS forward pass per clip for
    // byte-identical audio. The CLI caches it for the same
    // reason. Invalidated by set_voice(), since a different preset voice would
    // change what "neutral" means.
    std::vector<float> disclaimer_pcm;
    std::string disclaimer_text; // what disclaimer_pcm says, or its translation
    // One-shot latches for the two audit lines, so a long-running session
    // logs each condition once rather than per synthesis call.
    bool warned_clone_unmarked = false;
    bool logged_clone_consent = false;

    // Sticky session-level state (PLAN #59 partial unblock — the
    // capabilities matrix items that were previously CLI-only). Per-call
    // args still win when supplied; these are the fallback.
    std::shared_ptr<crispasr_tinyasr::Model> tinyasr_model;
    std::string source_language; // canary/cohere/voxtral source-lang hint
    std::string transcript_mode; // "" = backend default; Cohere Transcribe 2: "verbatim" | "clean"
    bool word_timestamps = true; // backends whose word times cost extra work (Cohere Transcribe 2) skip them when false
    std::string target_language; // canary/cohere/voxtral target-lang (≠ source ⇒ translate)
    // #329: the language a voice-cloning REFERENCE clip is spoken in. Distinct
    // from source_language, which for TTS already serves as the output-language
    // fallback when target_language is unset.
    std::string tts_reference_language;
    bool punctuation = true;              // canary/cohere per-call arg + post-process gate
    bool translate = false;               // whisper sticky --translate (others: use src/tgt mismatch)
    bool chatterbox_cfg_explicit = false; // preserve caller override over auto cross-lingual CFG

    // Acoustic language detected by the last transcribe (whisper only —
    // whisper_full_lang_id → whisper_lang_str, an ISO-639-1 code). Set on
    // every whisper dispatch; empty for other backends, where
    // crispasr_session_detected_language falls back to the source-language
    // hint or "unknown". This is the in-decode acoustic signal, distinct
    // from the backend-agnostic text-LID pass (crispasr_text_detect_language).
    std::string detected_lang;

    // --punc-model post-processor (set via crispasr_session_set_punc_model).
    // Held as void* so the struct doesn't depend on the optionally-compiled
    // fireredpunc/pcs headers; at most one is non-null. Applied per segment
    // after transcription (gated on `punctuation`), mirroring the CLI/server.
    void* punc_ctx = nullptr; // fireredpunc_context*
    void* pcs_ctx = nullptr;  // pcs_context*
    // Free-form audio Q&A prompt for instruct-tuned audio-LLM backends
    // (voxtral / voxtral4b / qwen3-asr). When non-empty, replaces the
    // standard "lang:<X>[TRANSCRIBE]" suffix with `[/INST]<prompt>`,
    // causing the LLM to answer the question instead of transcribing
    // verbatim. Empty means "transcribe normally" — the historical
    // default.
    std::string ask;
    // Best-of-N: run N independent decodes and keep the lowest-perplexity
    // one. Only effective when temperature > 0. Default 1 (no resampling).
    int best_of = 1;
    int max_new_tokens = 0;
    // Issue #574: Dynamic token budget proportional to piece audio length.
    // When > 0, each piece gets max(max_new_tokens_min, round(rate * piece_seconds)).
    // If flat max_new_tokens is also set (> 0), piece budget is capped at max_new_tokens.
    float max_new_tokens_per_second = 0.0f;
    int max_new_tokens_min = 0;
    // Issue #574: Session-level auto-chunking controls.
    // autochunk_enabled: -1 = unset (use CRISPASR_SESSION_AUTOCHUNK or default true),
    //                     0 = explicitly disabled,
    //                     1 = explicitly enabled.
    // autochunk_seconds:  0 = unset (use CRISPASR_SESSION_CHUNK_SECONDS or the backend default),
    //                    >0 = explicit chunk window in seconds.
    int autochunk_enabled = -1;
    int autochunk_seconds = 0;
    // #360: floor on generated audio length for the MOSS TTS backends, applied
    // at the synth-params site the way `language` is. -1 = leave the model's
    // own default (0 = no floor). Not a runtime setter because moss exposes
    // none; the CLI does the same thing with params.tts_min_speech_tokens.
    int tts_min_speech_tokens = -1;
    float frequency_penalty = 0.0f;
    float temperature = 0.0f; // 0 = greedy / backend default
    uint64_t seed = 0;        // 0 = time-based
    // Session-level sampling knobs for decoders that read them at transcribe
    // time (MOSS-Diarize, #564). -1 = unset. do_sample: 0 forces greedy, 1
    // samples (temperature 1.0 when none was set), unset samples iff
    // temperature > 0. top_k <= 0 / top_p outside (0,1) disable filtering.
    int do_sample = -1;
    int top_k = -1;
    float top_p = -1.0f;

    // ── §90 session-level beam-search width ──────────────────────────────
    // beam_size > 1 activates beam search for backends that support it:
    //   whisper        — native BEAM_SEARCH strategy
    //   qwen3-asr      — via core_beam_decode::run_with_probs (replay)
    //   granite*        — via core_beam_decode::run_with_probs
    //   voxtral         — via core_beam_decode::run_with_probs
    //   glm-asr         — glm_asr_set_beam_size (per-backend setter)
    //   kyutai-stt      — kyutai_stt_set_beam_size
    //   firered         — firered_asr_set_beam_size
    //   moonshine       — moonshine_set_beam_size
    //   omniasr-llm     — omniasr_set_beam_size
    //   canary          — canary_set_beam_size (branched-KV AED beam)
    //   cohere          — cohere_set_beam_size (branched-KV AED beam)
    // Silent no-op for: voxtral4b (streaming, no beam hook), CTC/NAR backends.
    // Default 1 preserves greedy bit-identical output for ASR backends. The
    // explicit bit lets model families with a different documented default
    // (M2M100/WMT21 uses beam 5) distinguish "unset" from an explicit 1.
    int beam_size = 1;
    bool beam_size_explicit = false;

    // Opt-in capture of the per-frame CTC logits on backends that produce a
    // dense CTC grid (Omni CTC, wav2vec2/hubert/data2vec, canary-ctc), via
    // crispasr_session_set_return_logits. Off by default so the normal path
    // doesn't pay the [vocab × frames] copy; when on, the result carries the
    // logit grid for downstream forced alignment.
    bool return_logits = false;
    // PLAN.md §W5: set while transcribing a VAD-STITCHED buffer. On that path
    // the timestamps reaching transcribe_lang are stitched-timeline — silence
    // has been removed and replaced with uniform 0.1 s joins — so every pair of
    // segments looks 10 cs apart and the repeat-merge would collapse utterances
    // that are actually minutes apart in the real audio. The merge is therefore
    // deferred until crispasr_session_transcribe_vad_lang has remapped the
    // timestamps back to the real timeline. Cap and filter are
    // timestamp-independent and still run inline.
    bool hygiene_defer_merge = false;

    // Whisper text-suppression + prompt-carry extras (whisper-only).
    // Map 1-to-1 onto wparams.suppress_nst / suppress_regex /
    // carry_initial_prompt on every transcribe dispatch.
    //
    // Defaults match whisper_full_default_params: nst off,
    // regex empty (no suppression), carry off. Set via the
    // matching C-ABI `crispasr_session_set_whisper_decode_extras`.
    bool whisper_suppress_nst = false;
    std::string whisper_suppress_regex;
    bool whisper_carry_initial_prompt = false;

    // Whisper decoder-fallback thresholds (whisper-only — none of
    // these fields exist on the other backends' wparams equivalent).
    //
    // Defaults are the same as `whisper_full_default_params` so an
    // unmodified session matches whisper.cpp's stock behaviour. The
    // values get written into wparams.{entropy,logprob,no_speech}
    // _thold + wparams.temperature_inc on every whisper transcribe
    // dispatch — same shape as the other sticky setters.
    //
    // Set `temperature_inc = 0.0f` to disable the temperature-
    // fallback loop entirely (= the CLI's `--no-fallback`).
    float entropy_thold = 2.4f;
    float logprob_thold = -1.0f;
    float no_speech_thold = 0.6f;
    float temperature_inc = 0.2f;

    // Per-token top-N alternative-candidate capture (whisper greedy
    // decode only). 0 = off (default). Written into wparams.alt_n on
    // every whisper dispatch. UI caps at 5 to keep memory tame at
    // ~50 KB/min of audio.
    int alt_n = 0;

    // GBNF grammar-constrained sampling state (whisper backend only —
    // wparams.grammar_rules lives in whisper_full_params, no analog
    // on other backends today).
    //
    // Lifecycle:
    //   * `crispasr_session_set_grammar_text(s, "<gbnf>", "root", 100.0f)`
    //     re-parses the source, populates `grammar_parsed` + the cached
    //     `grammar_rules_ptrs` vector, and stores the root rule name.
    //   * An empty `grammar_text` means "no grammar"; the transcribe
    //     path skips the rules-wiring branch and runs unconstrained.
    //   * `grammar_rules_ptrs` is a vector of POINTERS into
    //     `grammar_parsed.rules`. Both must outlive the transcribe call,
    //     so they're members of the session, not stack locals.
    std::string grammar_text;
    std::string grammar_root_rule;
    float grammar_penalty = 100.0f; // whisper.cpp default
    grammar_parser::parse_state grammar_parsed;
    std::vector<const whisper_grammar_element*> grammar_rules_ptrs;
    uint32_t grammar_root_rule_id = 0;
    bool grammar_active = false;
    // crispasr_session_set_grammar_strict: no end-of-text until the grammar
    // is complete (see whisper_full_params.grammar_strict). Off by default.
    bool grammar_strict = false;

    // Session-level hotwords for contextual biasing (PLAN §5.26.2).
    // Stored as a comma-separated string; parsed into per-backend form
    // on the next transcribe call. For parakeet CTC/TDT, the parsed
    // words are fed to parakeet_set_hotwords(); for LLM backends, they
    // are injected into the ask prompt.
    std::string hotwords;
    float hotwords_boost = 1.5f;

    // Issue #208: explicit chunked-encode override for the Parakeet backend.
    // crispasr_session_transcribe_chunked[_lang] sets these for the duration
    // of a single call (restored by a scope guard) to force the bounded
    // long-form path (overlapping-window merge for non-JA, streamed encoder
    // for JA) with caller-chosen window sizes, bypassing the length-based
    // auto-selection in transcribe_single. -1 = unset. chunk == 0 (when
    // forced) means "keep the per-model defaults".
    int parakeet_force_chunk_seconds = -1;
    int parakeet_force_overlap_seconds = -1;
    // Issue #257: parakeet/canary local-attention window (encoder frames) —
    // NeMo rel_pos_local_attn, bounds long-audio encoder VRAM. INT_MIN = unset
    // (keep the model default). Applied to parakeet_ctx before each transcribe.
    int parakeet_att_context_left = INT_MIN;
    int parakeet_att_context_right = INT_MIN;
    // Whisper audio context: bounds encoder evaluation context (0 = full 1500 pad).
    int audio_ctx = 0;
    // Strided window refresh interval for Hikari streaming (-1 = default 16, 0 = exact).
    int hikari_refresh_stride = -1;

    // Issue #208: per-session progress callback for long-form (chunked)
    // transcription. Fired once per finished window from the chunked merge
    // path with (processed_samples, total_samples). nullptr = disabled.
    crispasr_progress_callback progress_cb = nullptr;
    void* progress_ud = nullptr;

    // Per-segment streaming callback — fired for every committed segment
    // at the end of each transcribe call. Defaults to _default_segment_cb
    // which feeds the global polling buffer for Dart FFI.
    crispasr_segment_callback segment_cb = nullptr;
    void* segment_ud = nullptr;

    // Per-token streaming callback — fired for every decoded text token
    // during LLM-based ASR. Defaults to _default_token_cb which feeds
    // the global polling buffer for Dart FFI.
    crispasr_token_callback token_cb = nullptr;
    void* token_ud = nullptr;

    // Per-session polling buffers fed by the default segment/token callbacks
    // (Dart FFI path; ud = the owning session). Scoped to the session so two
    // sessions can't interleave or drain each other's output. The session-less
    // polling API (crispasr_drain_streamed_segments etc.) delegates to the
    // session that most recently streamed via the default callbacks.
    std::mutex stream_mutex;
    std::vector<crispasr_session_seg> streamed_segments;
    std::vector<std::string> streamed_tokens;
    std::atomic<int> streamed_seg_count{0};
    std::atomic<int> streamed_tok_count{0};
    std::string token_drain_buf; // backing store for crispasr_drain_streamed_tokens

    // Exactly one of these pointers is non-null based on `backend`.
    whisper_context* whisper_ctx = nullptr;
#ifdef CA_HAVE_PARAKEET
    parakeet_context* parakeet_ctx = nullptr;
#endif
#ifdef CA_HAVE_NEMOTRON
    nemotron_context* nemotron_ctx = nullptr;
#endif
#ifdef CA_HAVE_GIGAAM
    gigaam_context* gigaam_ctx = nullptr;
#endif
#ifdef CA_HAVE_XASR
    xasr_context* xasr_ctx = nullptr;
#endif
#ifdef CA_HAVE_DOLPHIN
    dolphin_context* dolphin_ctx = nullptr;
#endif
#ifdef CA_HAVE_CANARY
    canary_context* canary_ctx = nullptr;
#endif
#ifdef CA_HAVE_CANARY_QWEN
    canary_qwen_context* canary_qwen_ctx = nullptr;
#endif
#ifdef CA_HAVE_INDEX_ECHO
    index_echo_context* index_echo_ctx = nullptr;
#endif
#ifdef CA_HAVE_LFM2_AUDIO
    lfm2_audio_context* lfm2_audio_ctx = nullptr;
#endif
#ifdef CA_HAVE_LFM3_AUDIO
    lfm3_audio_context* lfm3_audio_ctx = nullptr;
#endif
#ifdef CA_HAVE_MINI_OMNI2
    mini_omni2_context* mini_omni2_ctx = nullptr;
#endif
#ifdef CA_HAVE_SIDON
    sidon_context* sidon_ctx = nullptr;
#endif
#ifdef CA_HAVE_QWEN3
    qwen3_asr_context* qwen3_ctx = nullptr;
#endif
#ifdef CA_HAVE_HIGGS_STT
    higgs_stt_context* higgs_ctx = nullptr;
#endif
#ifdef CA_HAVE_COHERE_V2
    cohere_v2_context* cohere_v2_ctx = nullptr;
#endif
#ifdef CA_HAVE_COHERE
    cohere_context* cohere_ctx = nullptr;
#endif
#ifdef CA_HAVE_GRANITE
    granite_speech_context* granite_ctx = nullptr;
#endif
#ifdef CA_HAVE_GRANITE_NLE
    // granite-speech-4.1-2b-nar — non-autoregressive variant. Different
    // pipeline (single LLM forward pass + edit-slot greedy decode); the
    // simpler high-level `granite_nle_transcribe` entry handles it, no
    // need to mirror the granite_speech multi-step plumbing.
    granite_nle_context* granite_nle_ctx = nullptr;
#endif
#ifdef CA_HAVE_FUNASR
    funasr_context* funasr_ctx = nullptr;
#endif
#ifdef CA_HAVE_PARAFORMER
    paraformer_context* paraformer_ctx = nullptr;
#endif
#ifdef CA_HAVE_SENSEVOICE
    sensevoice_context* sensevoice_ctx = nullptr;
#endif
#ifdef CA_HAVE_CTC
    // Shared between the fastconformer-ctc and canary-ctc backends — they
    // load different GGUFs but go through the same canary_ctc_* compute
    // pipeline.
    canary_ctc_context* ctc_ctx = nullptr;
#endif
#ifdef CA_HAVE_VOXTRAL
    voxtral_context* voxtral_ctx = nullptr;
#endif
#ifdef CA_HAVE_VOXTRAL4B
    voxtral4b_context* voxtral4b_ctx = nullptr;
#endif
#ifdef CA_HAVE_WAV2VEC2
    // wav2vec2_model is a C++ struct by-value; we heap-allocate it so
    // Dart can carry a pointer. `nullptr` means this slot is unused.
    wav2vec2_model* wav2vec2_ctx = nullptr;
#endif
#ifdef CA_HAVE_VIBEVOICE
    vibevoice_context* vibevoice_ctx = nullptr;
#endif
#ifdef CA_HAVE_KUGELAUDIO
    kugelaudio_context* kugelaudio_ctx = nullptr;
#endif
#ifdef CA_HAVE_ZONOS
    zonos_tts_context* zonos_ctx = nullptr;
#endif
#ifdef CA_HAVE_QWEN3_TTS
    qwen3_tts_context* qwen3_tts_ctx = nullptr;
    bool qwen3_tts_voice_loaded = false;
#endif
#ifdef CA_HAVE_MIOTTS
    miotts_context* miotts_ctx = nullptr;
#ifdef CA_HAVE_ZONOS3
    zonos3_tts_context* zonos3_ctx = nullptr;
#endif
#endif
#ifdef CA_HAVE_ARKTTS
    arktts_context* arktts_ctx = nullptr;
#endif
#ifdef CA_HAVE_CONFUCIUS4_TTS
    confucius4_tts_context* confucius4_ctx = nullptr;
#endif
#ifdef CA_HAVE_BT2_TTS
    breeze_tts_2_context* bt2_ctx = nullptr;
    std::string bt2_instruct;
    std::string moss_tts_instruct;  // voice description, passed per call
    float bt2_cfg_scale = 1.0f;     // upstream's default: the instruction prompt alone
    std::vector<float> bt2_ref_pcm; // ref pcm data from  *.wav (set_voice)
    std::string bt2_ref_text;       // ref transcription for *.wav cloning
#endif
#ifdef CA_HAVE_PIANO_TRANSCRIPTION
    piano_transcription_ctx* piano_ctx = nullptr;
#endif
#ifdef CA_HAVE_BASIC_PITCH
    // Second model behind the same note-event surface. It is NOT
    // piano-specific, but the task and the flat note layout are identical, so
    // it reuses crispasr_session_piano* rather than growing a parallel API.
    basic_pitch_ctx* basic_pitch_ctx_ = nullptr;
#endif
#ifdef CA_HAVE_MT3
    // Third model behind the same note-event surface. MT3 is multi-instrument
    // and its notes carry a General-MIDI program; the flat 4-float note layout
    // of crispasr_session_piano_notes() has no slot for it, so the program is
    // NOT exposed through this ABI. Callers that need it use the --piano CLI
    // (JSON form) or mt3.h directly.
    mt3_context* mt3_ctx = nullptr;
#endif
#ifdef CA_HAVE_ONSETS_AND_FRAMES
    // Fourth model behind the same note-event surface. Piano-specific like
    // piano-transcription, and like it 16 kHz in and note events out, so it
    // reuses crispasr_session_piano* rather than growing a parallel API.
    onsets_and_frames_ctx* oaf_ctx = nullptr;
#endif
#ifdef CA_HAVE_HFT_TRANSFORMER
    // Fifth model behind the same note-event surface, and the smallest: 5.5 M
    // parameters against Onsets & Frames' 26.5 M. Same contract — 16 kHz in,
    // note events out — so it reuses crispasr_session_piano* too.
    hft_transformer_ctx* hft_ctx = nullptr;
#endif
#ifdef CA_HAVE_MOSS_TTS
    moss_tts_context* moss_tts_ctx = nullptr;
#endif
#ifdef CA_HAVE_MOSS_TTS_LOCAL
    moss_tts_local_context* moss_tts_local_ctx = nullptr;
    moss_tts_local_synth_params* moss_tts_local_params = nullptr;
#endif
#ifdef CA_HAVE_OMNIVOICE
    omnivoice_context* omnivoice_ctx = nullptr;
#endif
#ifdef CA_HAVE_GLMASR
    void* glmasr_ctx = nullptr;
#endif
#ifdef CA_HAVE_MEL_BAND_ROFORMER
    mel_band_roformer_context* mbr_ctx = nullptr;
    mel_band_roformer_result* mbr_last_result = nullptr;
#endif
#ifdef CA_HAVE_SCNET
    scnet_context* scnet_ctx = nullptr;
    scnet_result* scnet_last_result = nullptr;
#endif
#ifdef CA_HAVE_MINI_BS_ROFORMER
    mini_bs_roformer_context* mini_bsr_ctx = nullptr;
    mini_bs_roformer_result* mini_bsr_last_result = nullptr;
#endif
#ifdef CA_HAVE_VOICE_ISOLATOR
    // #602: the model is mono; the session separation contract (and every
    // binding) reads interleaved stereo stems, so the two mono outputs are
    // duplicated to L=R here.
    voice_isolator_context* vi_ctx = nullptr;
    std::vector<std::vector<float>> vi_stems;
    int vi_n_samples = 0;
#endif
#ifdef CA_HAVE_MT_SIDON
    // #675: mono stems duplicated to L=R, like the voice isolator's.
    mt_sidon_context* mts_ctx = nullptr;
    std::vector<std::vector<float>> mts_stems;
    int mts_n_samples = 0;
#endif
#ifdef CA_HAVE_HTDEMUCS
    htdemucs_context* htdemucs_ctx = nullptr;
    htdemucs_result* htdemucs_last_result = nullptr;
#endif
#ifdef CA_HAVE_RVC_SVC
    rvc_svc_context* rvc_ctx = nullptr;
    rvc_svc_result* rvc_last = nullptr;
#endif
#ifdef CA_HAVE_MEANVC2
    meanvc2_context* meanvc2_ctx = nullptr;
#endif
#ifdef CA_HAVE_TABCNN
    // Emission scores from the last crispasr_session_tab() call, kept alive so
    // the flat view below stays valid until the next call or session close.
    tabcnn_context* tabcnn_ctx = nullptr;
    std::vector<float> tabcnn_last_logp;
    int tabcnn_last_frames = 0;
#endif
#ifdef CA_HAVE_BTC_CHORDS
    btc_chords_context* btc_ctx = nullptr;
    // Flat {start_ms, end_ms, label, confidence} per span. Built once per
    // recognize() so crispasr_session_chords_spans can hand out a typed-array
    // view, for the same reason piano_notes is flat: a mixed int/float struct
    // read through a float view misreads the int lane.
    std::vector<float> btc_last_spans;
    std::vector<std::string> btc_last_names;
#endif
#ifdef CA_HAVE_BEAT_THIS
    beat_this_context* beat_ctx = nullptr;
    // Flat {time_s, is_downbeat} per beat, for the same reason btc_last_spans
    // is flat: a mixed int/float struct read through a float view misreads the
    // int lane. is_downbeat is therefore 0.0f or 1.0f, not an int.
    std::vector<float> beat_last_events;
#endif
#ifdef CA_HAVE_CREPE
    crepe_context* crepe_ctx = nullptr;
    std::vector<crepe_frame> crepe_last_frames;
#endif
#if defined(CA_HAVE_PIANO_TRANSCRIPTION) || defined(CA_HAVE_BASIC_PITCH) || defined(CA_HAVE_MT3) ||                    \
    defined(CA_HAVE_ONSETS_AND_FRAMES) || defined(CA_HAVE_HFT_TRANSFORMER)
    // Flattened {onset_ms, offset_ms, midi, velocity} per note. Flattened
    // rather than kept as piano_note_event[] so the C ABI can hand out one
    // contiguous float view (see crispasr_session_piano_notes).
    //
    // Guarded by all three note-event backends, not by PIANO_TRANSCRIPTION
    // alone and not nested inside CA_HAVE_CREPE. It used to be both: a build
    // with basic-pitch or MT3 but without CREPE would not have compiled the
    // very branches that push into it, and one without piano-transcription
    // had crispasr_session_piano_n_notes reporting a count while
    // crispasr_session_piano_notes returned nullptr.
    std::vector<float> piano_last_notes;

    // GM program per note, parallel to piano_last_notes, -1 where the model
    // does not identify an instrument.
    //
    // MT3's whole point is that it is multi-instrument — mt3_note_event
    // carries program, instrument and is_drum — and the flat float record
    // above has nowhere to put that. Rather than widen a layout every
    // existing reader depends on, this is a parallel array reached through
    // its own accessor: callers that do not ask are unaffected.
    std::vector<int> piano_last_programs;
#endif
#ifdef CA_HAVE_KYUTAI
    void* kyutai_ctx = nullptr;
#endif
#ifdef CA_HAVE_FIRERED
    void* firered_ctx = nullptr;
#endif
#ifdef CA_HAVE_HIKARI
    hikari_context* hikari_ctx = nullptr;
    whisper_vad_context* hikari_vad = nullptr; // Silero: drives the policy's wait penalty
#endif
#ifdef CA_HAVE_MOONSHINE
    void* moonshine_ctx = nullptr;
#endif
#ifdef CA_HAVE_MOONSHINE_STREAMING
    void* moonshine_streaming_ctx = nullptr;
#ifdef CRISPASR_HAS_ONNX
    moonshine_onnx_context* moonshine_onnx_ctx = nullptr;
#endif
#endif
#ifdef CA_HAVE_GEMMA4_E2B
    void* gemma4_e2b_ctx = nullptr;
#endif
#ifdef CA_HAVE_OMNIASR
    void* omniasr_ctx = nullptr;
#endif
#ifdef CA_HAVE_ORPHEUS
    orpheus_context* orpheus_ctx = nullptr;
    bool orpheus_codec_loaded = false;
#endif
#ifdef CA_HAVE_TADA
    tada_context* tada_ctx = nullptr;
    // #201: optional explicit encoder/aligner GGUF paths for on-the-fly voice
    // cloning from a WAV + transcript. When empty, set_voice auto-resolves them
    // next to the model / in the cache dir.
    std::string tada_makeref_encoder;
    std::string tada_makeref_aligner;
#endif
#ifdef CA_HAVE_KOKORO
    kokoro_context* kokoro_ctx = nullptr;

    // #316: synthesize these phonemes verbatim instead of running the G2P over
    // the text. The seam between text processing and the acoustic model — set
    // it to reproduce another implementation's pronunciation exactly, or to
    // tell a G2P bug from a model bug. Honoured by kokoro and piper.
    std::string tts_phonemes;
#endif
#ifdef CA_HAVE_VOXTRAL_TTS
    voxtral_tts_context* voxtral_tts_ctx = nullptr;
    std::string voxtral_tts_voice; // preset voice name (set via set_voice)
#endif
#ifdef CA_HAVE_CHATTERBOX
    chatterbox_context* chatterbox_ctx = nullptr;
#endif
#ifdef CA_HAVE_BANANAMIND_TTS
    bananamind_tts_context* bananamind_tts_ctx = nullptr;
#endif
#ifdef CA_HAVE_OUTETTS
    outetts_context* outetts_ctx = nullptr;
#endif
#ifdef CA_HAVE_CSM
    csm_tts_context* csm_tts_ctx = nullptr;
#endif
#ifdef CA_HAVE_DIA
    dia_tts_context* dia_tts_ctx = nullptr;
#endif
#ifdef CA_HAVE_DOTS_TTS
    dots_tts_context* dots_tts_ctx = nullptr;
#endif
#ifdef CA_HAVE_FIREREDTTS3
    fireredtts3_tts_context* fireredtts3_ctx = nullptr;
#endif
#ifdef CA_HAVE_POCKET
    pocket_tts_context* pocket_tts_ctx = nullptr;
#endif
#ifdef CA_HAVE_POKKA
    pokka_tts_context* pokka_tts_ctx = nullptr;
#endif
#ifdef CA_HAVE_FASTPITCH
    fastpitch_tts_context* fastpitch_ctx = nullptr;
#endif
#ifdef CRISPASR_HAVE_MMS_GRC
    mms_grc_context* mms_grc_ctx = nullptr;
#endif
#ifdef CA_HAVE_TINY_VOCA
    tiny_voca_context* tiny_voca_ctx = nullptr;
#endif
#ifdef CA_HAVE_SPEECHT5
    speecht5_tts_context* speecht5_ctx = nullptr;
    std::vector<float> speecht5_speaker; // 512-d x-vector
#endif
#ifdef CA_HAVE_BARK
    bark_context* bark_ctx = nullptr;
#endif
#ifdef CA_HAVE_PARLER_TTS
    parler_tts_context* parler_tts_ctx = nullptr;
    std::string parler_description; // voice description for T5 conditioning
#endif
#ifdef CA_HAVE_VOXCPM2
    voxcpm2_context* voxcpm2_ctx = nullptr;
    std::vector<float> voxcpm2_ref_pcm; // 16 kHz mono cloning reference
#endif
#ifdef CA_HAVE_VOXCPM2_VAE
    voxcpm2_vae_context* voxcpm2_vae_ctx = nullptr;
#endif
#ifdef CA_HAVE_COSYVOICE3
    cosyvoice3_tts_context* cosyvoice3_ctx = nullptr;
    std::string cosyvoice3_voice;    // bank voice name OR *.wav clone path (set_voice)
    std::string cosyvoice3_ref_text; // ref transcription for *.wav cloning
    std::string cosyvoice3_camp_path;
    std::string cosyvoice3_s3tok_path;
    // The voices bundle cosyvoice3 resolved at open. set_voice() classifies a
    // bank entry from this file; without it a bare bank name (the header's own
    // example, "fleurs-en") names nothing on disk and every zero-shot clone in
    // the bundle read as a preset — no [CONSENT] line, no Art. 50(4) warning.
    std::string cosyvoice3_voices_path;
    bool cosyvoice3_cloning_models_loaded = false;
    std::mutex cosyvoice3_cloning_mutex;
#endif
#ifdef CA_HAVE_INDEXTTS
    indextts_context* indextts_ctx = nullptr;
    std::vector<float> indextts_ref_pcm; // 24 kHz mono cloning reference
#endif
#ifdef CA_HAVE_F5TTS
    f5_tts_context* f5tts_ctx = nullptr;
#endif
#ifdef CA_HAVE_IRODORI_TTS
    irodori_tts_context* irodori_ctx = nullptr;
#endif
#ifdef CA_HAVE_SUPERTONIC
    supertonic_context* supertonic_ctx = nullptr;
#endif
#ifdef CA_HAVE_PIPER
    piper_tts_context* piper_ctx = nullptr;
#endif
#ifdef CA_HAVE_MELOTTS
    melotts_context* melotts_ctx = nullptr;
#endif
#ifdef CA_HAVE_OPEN_VOICE2
    openvoice2_context* ov2_ctx = nullptr;
    std::vector<float> ov2_ref_pcm; // ref pcm data from  *.wav (set_voice)
#endif
#ifdef CA_HAVE_M2M100
    m2m100_context* m2m100_ctx = nullptr;
#endif
#ifdef CA_HAVE_T5_TRANSLATE
    t5_translate_context* t5_translate_ctx = nullptr;
#endif
#ifdef CA_HAVE_MIMO_ASR
    mimo_asr_context* mimo_asr_ctx = nullptr;
#endif
#ifdef CA_HAVE_ARK_ASR
    ark_asr_context* ark_asr_ctx = nullptr;
#endif
#ifdef CA_HAVE_MOSS_AUDIO
    moss_audio_context* moss_audio_ctx = nullptr;
#endif
#ifdef CA_HAVE_HOJO_ASR
    hojo_asr_context* hojo_asr_ctx = nullptr;
#endif
#ifdef CA_HAVE_MOSS_TRANSCRIBE
    moss_transcribe_context* moss_transcribe_ctx = nullptr;
#ifdef CA_HAVE_JAIS_ASR
    jais_asr_context* jais_asr_ctx = nullptr;
#endif
#endif
#ifdef CA_HAVE_MOSS_DIARIZE
    moss_diarize_context* moss_diarize_ctx = nullptr;
#endif
#ifdef CA_HAVE_DOTS_SCRIBE
    dots_scribe_context* dots_scribe_ctx = nullptr;
#endif
};

struct crispasr_session_result {
    std::vector<crispasr_session_seg> segments;
    std::string backend;
    // Per-frame CTC logits, populated only when the session opted in via
    // crispasr_session_set_return_logits and the backend produces a dense CTC
    // grid (Omni CTC, wav2vec2/hubert/data2vec, canary-ctc). Frame-major:
    // logits[t * n_logit_vocab + v]. Raw pre-softmax for Omni & wav2vec2;
    // log-probabilities for canary-ctc (log-softmax is idempotent on it, so a
    // consumer can log-softmax uniformly). Empty otherwise.
    std::vector<float> logits;
    int n_logit_vocab = 0;
    int n_logit_frames = 0;
    // The decoder fell into a repetition loop that the loop guard could not
    // repair, so decoding stopped early and the text misses the speech after
    // the loop. transcribe_autochunk decodes such a piece again in halves.
    bool looped = false;
};

// #533: finalize assembled strings before publishing callbacks or results.
// Byte-level tokens may contain partial characters; repairing those pieces
// individually would corrupt valid Chinese/Korean text. Getters stay read-only.
static void normalize_session_result_utf8(crispasr_session_result* r) {
    if (!r)
        return;
    for (auto& seg : r->segments) {
        core_utf8::replace_invalid(seg.text);
        core_utf8::replace_invalid(seg.speaker);
        for (auto& word : seg.words) {
            core_utf8::replace_invalid(word.text);
            for (auto& alt : word.alts)
                core_utf8::replace_invalid(alt.text);
        }
    }
}

// ── Streamed-segment/token polling (Dart FFI path) ──────────────────────
// The default callbacks push into the OWNING SESSION's buffers (ud = the
// session), so two sessions — concurrent or sequential — can't interleave
// or drain each other's output. The session-less polling API below keeps
// its historical signatures by delegating to the session that most
// recently streamed via the default callbacks.
//
// Lock order: g_stream_session_mtx before s->stream_mutex. session_close
// unregisters under g_stream_session_mtx before tearing down, so a drain
// holding that mutex can never race a concurrent free.
static std::mutex g_stream_session_mtx;
static crispasr_session* g_stream_session = nullptr;

static void _register_stream_session(crispasr_session* s) {
    std::lock_guard<std::mutex> reg(g_stream_session_mtx);
    g_stream_session = s;
}

// Cap on each per-session polling buffer. Non-polling consumers (Go/Java/C#
// bindings call session_transcribe with the default callbacks but never
// drain) would otherwise grow a long-lived session's buffer without bound.
// On overflow the OLDEST half is dropped — a polling consumer that lags this
// far behind loses history, not recent segments. 4096 segments/tokens is far
// beyond any real polling lag (Dart drains every few hundred ms).
static constexpr size_t CA_STREAM_BUF_CAP = 4096;

template <typename T> static void _trim_stream_buffer(std::vector<T>& buf) {
    if (buf.size() >= CA_STREAM_BUF_CAP)
        buf.erase(buf.begin(), buf.begin() + (long)(buf.size() / 2));
}

static void _default_segment_cb(const char* text, int64_t t0, int64_t t1, int /*idx*/, void* ud) {
    auto* s = (crispasr_session*)ud;
    if (!s)
        return;
    _register_stream_session(s);
    std::lock_guard<std::mutex> lk(s->stream_mutex);
    _trim_stream_buffer(s->streamed_segments);
    crispasr_session_seg seg;
    seg.text = text;
    seg.t0 = t0;
    seg.t1 = t1;
    s->streamed_segments.push_back(std::move(seg));
    s->streamed_seg_count.store((int)s->streamed_segments.size(), std::memory_order_relaxed);
}

static void _default_token_cb(const char* text, int /*idx*/, void* ud) {
    auto* s = (crispasr_session*)ud;
    if (!s)
        return;
    _register_stream_session(s);
    std::lock_guard<std::mutex> lk(s->stream_mutex);
    _trim_stream_buffer(s->streamed_tokens);
    s->streamed_tokens.push_back(text);
    s->streamed_tok_count.store((int)s->streamed_tokens.size(), std::memory_order_relaxed);
}

CA_EXPORT int crispasr_get_streamed_segment_count(void) {
    std::lock_guard<std::mutex> reg(g_stream_session_mtx);
    return g_stream_session ? g_stream_session->streamed_seg_count.load(std::memory_order_relaxed) : 0;
}

CA_EXPORT crispasr_session_result* crispasr_drain_streamed_segments(void) {
    std::lock_guard<std::mutex> reg(g_stream_session_mtx);
    crispasr_session* s = g_stream_session;
    if (!s)
        return nullptr;
    std::lock_guard<std::mutex> lk(s->stream_mutex);
    if (s->streamed_segments.empty())
        return nullptr;
    auto* r = new crispasr_session_result;
    r->segments = std::move(s->streamed_segments);
    s->streamed_segments.clear();
    s->streamed_seg_count.store(0, std::memory_order_relaxed);
    normalize_session_result_utf8(r);
    return r;
}

CA_EXPORT void crispasr_reset_streamed_segments(void) {
    std::lock_guard<std::mutex> reg(g_stream_session_mtx);
    crispasr_session* s = g_stream_session;
    if (!s)
        return;
    std::lock_guard<std::mutex> lk(s->stream_mutex);
    s->streamed_segments.clear();
    s->streamed_seg_count.store(0, std::memory_order_relaxed);
}

CA_EXPORT int crispasr_get_streamed_token_count() {
    std::lock_guard<std::mutex> reg(g_stream_session_mtx);
    return g_stream_session ? g_stream_session->streamed_tok_count.load(std::memory_order_relaxed) : 0;
}

CA_EXPORT const char* crispasr_drain_streamed_tokens(int* out_count) {
    std::lock_guard<std::mutex> reg(g_stream_session_mtx);
    crispasr_session* s = g_stream_session;
    if (!s) {
        if (out_count)
            *out_count = 0;
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(s->stream_mutex);
    if (s->streamed_tokens.empty()) {
        if (out_count)
            *out_count = 0;
        return nullptr;
    }
    // Concatenate all tokens into a single string, separated by null bytes.
    // Caller reads N strings from the returned buffer, which stays valid
    // until the next drain on this session or the session is closed.
    std::string& buf = s->token_drain_buf;
    buf.clear();
    for (const auto& t : s->streamed_tokens) {
        buf += t;
        buf += '\0';
    }
    if (out_count)
        *out_count = (int)s->streamed_tokens.size();
    s->streamed_tokens.clear();
    s->streamed_tok_count.store(0, std::memory_order_relaxed);
    // `buf` is a reference to the persistent session member `s->token_drain_buf`
    // (not a local), so the returned pointer stays valid until the next drain or
    // session close, as documented above. cppcheck's stlcstr heuristic can't see
    // the alias — this is a false positive, not a dangling pointer.
    // cppcheck-suppress stlcstr
    return buf.c_str();
}

CA_EXPORT void crispasr_reset_streamed_tokens() {
    std::lock_guard<std::mutex> reg(g_stream_session_mtx);
    crispasr_session* s = g_stream_session;
    if (!s)
        return;
    std::lock_guard<std::mutex> lk(s->stream_mutex);
    s->streamed_tokens.clear();
    s->streamed_tok_count.store(0, std::memory_order_relaxed);
}

// Fire the session's segment callback for every segment in `r`.
// Called from the public transcribe entry points after the result is built.
static void _fire_segment_callbacks(crispasr_session* s, crispasr_session_result* r) {
    if (!s || !r || !s->segment_cb)
        return;
    for (int i = 0; i < (int)r->segments.size(); ++i) {
        const auto& seg = r->segments[i];
        s->segment_cb(seg.text.c_str(), seg.t0, seg.t1, i, s->segment_ud);
    }
}

// Per-token data fed into emit_words_from_tokens. Backends with their own
// token-prob APIs project into this shape so the word-grouping logic stays
// in one place. Defined before _fire_token_callbacks so that function can
// dereference its members (MSVC rejects an incomplete type there).
using ca_token_record = crispasr_session_seg::token;

// Fire the session's per-token callback for a vector of ca_token_record
// entries. Called from the transcribe paths after a segment's tokens have
// been decoded and detokenised.
static void _fire_token_callbacks(crispasr_session* s, const std::vector<ca_token_record>& toks) {
    if (!s || !s->token_cb)
        return;
    for (int i = 0; i < (int)toks.size(); ++i) {
        s->token_cb(toks[i].text.c_str(), i, s->token_ud);
    }
}

// Fire the session's per-token callback for each word of `r`, for backends
// that report words rather than tokens.
static void _fire_word_callbacks(crispasr_session* s, const crispasr_session_result* r) {
    if (!s || !r || !s->token_cb)
        return;
    int tok_idx = 0;
    for (const auto& seg : r->segments)
        for (const auto& w : seg.words)
            s->token_cb(w.text.c_str(), tok_idx++, s->token_ud);
}

// Thin alias — delegates to core_bpe::token_bytes_to_utf8() (§175 DRY).
static std::string gpt2_byte_decode(const std::string& s) {
    return core_bpe::token_bytes_to_utf8(s);
}

// SentencePiece-style word grouping. Each token's `text` either starts with a
// leading space (Latin convention: token is the start of a new word) or
// continues the previous word. Punctuation-only tokens attach to the previous
// word. Per-word probability is the arithmetic mean of contributing tokens'
// softmax probs — matches parakeet's word grouping convention.
static std::vector<crispasr_session_seg::word> emit_words_from_tokens(const std::vector<ca_token_record>& toks) {
    auto is_punct_only = [](const std::string& s) {
        if (s.empty())
            return false;
        for (char c : s) {
            unsigned char u = (unsigned char)c;
            if ((u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z') || (u >= '0' && u <= '9') || u >= 0x80)
                return false;
        }
        return true;
    };

    std::vector<crispasr_session_seg::word> out;
    crispasr_session_seg::word cur;
    bool have_cur = false;
    float cur_p_sum = 0.0f;
    int cur_p_cnt = 0;

    auto flush = [&]() {
        if (cur_p_cnt > 0)
            cur.p = cur_p_sum / (float)cur_p_cnt;
        else
            cur.p = 1.0f;
        out.push_back(std::move(cur));
        cur = {};
        cur_p_sum = 0.0f;
        cur_p_cnt = 0;
        have_cur = false;
    };

    for (const auto& tk : toks) {
        if (tk.text.empty())
            continue;
        if (tk.text == " ") {
            // Standalone space (CTC-style ▁ → ' ' emission) marks a word
            // boundary. Flush the current accumulating word but don't add
            // anything else.
            if (have_cur)
                flush();
            continue;
        }

        const bool has_leading_space = (tk.text[0] == ' ');
        const bool punct = is_punct_only(tk.text);

        if (has_leading_space && !punct && have_cur)
            flush();

        if (!have_cur) {
            cur.t0 = tk.t0;
            // Attribute the first content token's top-N alts to the
            // emitted word. Whisper tokens are sub-word (BPE-ish), so
            // for a multi-token word like "kubectl" → ["kub","ect","l"]
            // we surface alternatives of "kub" only. That's the
            // discriminating token in practice — if the user sees
            // "cubicle" as an alt for "kub", they know the model
            // wavered there. Full word-level enumeration would require
            // expanding a token-tree per word; out of scope for v1.
            cur.alts = tk.alts;
            have_cur = true;
        }
        cur.t1 = tk.t1;
        cur_p_sum += tk.p;
        cur_p_cnt += 1;
        cur.text += has_leading_space ? tk.text.substr(1) : tk.text;
    }
    if (have_cur)
        flush();
    return out;
}

// Match the CLI token-array cleanup while preserving native timing/probability.
static void filter_tokens_by_ngram_collapse(std::vector<ca_token_record>& tokens) {
    std::vector<std::string> texts;
    for (const auto& t : tokens)
        texts.push_back(t.text);
    const auto keep = core_ngram::fix_loops_keep_indices(texts);
    std::vector<ca_token_record> kept;
    kept.reserve(keep.size());
    for (int i : keep)
        kept.push_back(std::move(tokens[i]));
    tokens = std::move(kept);
}

// issue #218 follow-up: fix_loops() cleans a segment's flat `seg.text`, but
// `seg.words` (built independently, e.g. via emit_words_from_tokens() above)
// still carries every repeated word from the raw token stream. Filter
// `words` in place with the same collapse decision fix_loops() made on the
// corresponding text, so word-level consumers (SRT/VTT, JSON `words`) don't
// still show duplicates once the flat text looks clean.
static void filter_words_by_ngram_collapse(std::vector<crispasr_session_seg::word>& words) {
    if (words.empty())
        return;
    std::vector<std::string> word_texts;
    word_texts.reserve(words.size());
    for (const auto& w : words)
        word_texts.push_back(w.text);
    const std::vector<int> keep = core_ngram::fix_loops_keep_indices(word_texts);
    if (keep.size() == words.size())
        return;
    std::vector<crispasr_session_seg::word> filtered;
    filtered.reserve(keep.size());
    for (int idx : keep)
        filtered.push_back(std::move(words[idx]));
    words = std::move(filtered);
}

CA_EXPORT crispasr_session* crispasr_session_open_explicit(const char* model_path, const char* backend_name,
                                                           int n_threads) {
    if (!model_path || !backend_name)
        return nullptr;

    if (core_parakeet_gguf::reject_external_file(model_path))
        return nullptr;

    ensure_dynamic_backends_loaded();

    auto* s = new crispasr_session();
    s->model_path = model_path;
    s->backend = core_backend::canonical_runtime_name(backend_name);
#ifdef CRISPASR_HAS_ONNX
    if (s->backend.find("moonshine-") == 0 && s->backend.find("-onnx") != std::string::npos)
        s->backend = "moonshine-onnx";
#endif
    if (s->backend == "moonshine-tiny-de-dattazigzag")
        s->backend = "moonshine";
    s->n_threads = n_threads > 0 ? n_threads : 4;

    // Register the default segment callback so the Dart polling buffer
    // is populated out of the box. Users can override via
    // crispasr_session_set_segment_callback after open. ud is the session
    // itself: the default callbacks push into its per-session buffers.
    s->segment_cb = _default_segment_cb;
    s->segment_ud = s;

    // Register the default token callback so the Dart polling buffer
    // is populated out of the box for per-token streaming.
    s->token_cb = _default_token_cb;
    s->token_ud = s;

    if (s->backend == "tinyasr") {
        std::string error;
        s->tinyasr_model = crispasr_tinyasr::Model::load(model_path, s->n_threads, error);
        if (!s->tinyasr_model) {
            fprintf(stderr, "crispasr[tinyasr]: %s\n", error.c_str());
            delete s;
            return nullptr;
        }
        return s;
    }

    if (s->backend == "whisper") {
        whisper_context_params cparams = whisper_context_default_params();
        cparams.use_gpu = g_open_use_gpu_tls;
        cparams.flash_attn = g_open_flash_attn_tls;
        s->whisper_ctx = whisper_init_from_file_with_params(model_path, cparams);
        if (!s->whisper_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#ifdef CA_HAVE_PARAKEET
    if (s->backend == "parakeet" || s->backend == "reazonspeech" || s->backend == "phonon2") {
        if (s->backend == "phonon2")
            s->backend = "parakeet"; // shared transcribe/setter/free dispatch
        parakeet_context_params pp = parakeet_context_default_params();
        pp.n_threads = s->n_threads;
        pp.verbosity = g_open_verbosity_tls;
        pp.use_gpu = g_open_use_gpu_tls;
        // Parakeet's pre-existing toggle is named `use_flash`; the
        // unified open-params calls it `flash_attn`. Both map to the
        // same kernel switch in the encoder SA blocks.
        pp.use_flash = g_open_flash_attn_tls;
        s->parakeet_ctx = parakeet_init_from_file(model_path, pp);
        if (!s->parakeet_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_GIGAAM
    if (s->backend == "gigaam") {
        gigaam_context_params gp = gigaam_context_default_params();
        gp.n_threads = s->n_threads;
        gp.verbosity = g_open_verbosity_tls;
        gp.use_gpu = g_open_use_gpu_tls;
        gp.use_flash = g_open_flash_attn_tls;
        s->gigaam_ctx = gigaam_init_from_file(model_path, gp);
        if (!s->gigaam_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_XASR
    if (s->backend == "xasr") {
        xasr_context_params xp = xasr_context_default_params();
        xp.n_threads = s->n_threads;
        xp.verbosity = g_open_verbosity_tls;
        xp.use_gpu = g_open_use_gpu_tls;
        if (const char* v = std::getenv("CRISPASR_XASR_CHUNK_MS"))
            xp.chunk_ms = std::atoi(v);
        if (const char* v = std::getenv("CRISPASR_XASR_TAIL_PAD_MS"))
            xp.tail_pad_ms = std::atoi(v);
        s->xasr_ctx = xasr_init_from_file(model_path, xp);
        if (!s->xasr_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_DOLPHIN
    if (s->backend == "dolphin") {
        dolphin_context_params dp = dolphin_context_default_params();
        dp.n_threads = s->n_threads;
        dp.verbosity = g_open_verbosity_tls;
        dp.use_gpu = g_open_use_gpu_tls;
        s->dolphin_ctx = dolphin_init_from_file(model_path, dp);
        if (!s->dolphin_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_NEMOTRON
    if (s->backend == "nemotron") {
        nemotron_context_params np = nemotron_context_default_params();
        np.n_threads = s->n_threads;
        np.verbosity = g_open_verbosity_tls;
        np.use_gpu = g_open_use_gpu_tls;
        np.use_flash = g_open_flash_attn_tls;
        s->nemotron_ctx = nemotron_init_from_file(model_path, np);
        if (!s->nemotron_ctx) {
            delete s;
            return nullptr;
        }
        if (!s->source_language.empty())
            nemotron_set_language(s->nemotron_ctx, s->source_language.c_str());
        return s;
    }
#endif
#ifdef CA_HAVE_CANARY
    if (s->backend == "canary") {
        canary_context_params p = canary_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.use_flash = g_open_flash_attn_tls;
        s->canary_ctx = canary_init_from_file(model_path, p);
        if (!s->canary_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_CANARY_QWEN
    if (s->backend == "canary-qwen") {
        canary_qwen_context_params p = canary_qwen_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->canary_qwen_ctx = canary_qwen_init_from_file(model_path, p);
        if (!s->canary_qwen_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_INDEX_ECHO
    if (s->backend == "index-echo") {
        auto p = index_echo_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->index_echo_ctx = index_echo_init_from_file(model_path, p);
        if (!s->index_echo_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_LFM2_AUDIO
    if (s->backend == "lfm2-audio") {
        lfm2_audio_context_params p = lfm2_audio_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->lfm2_audio_ctx = lfm2_audio_init_from_file(model_path, p);
        if (!s->lfm2_audio_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_LFM3_AUDIO
    if (s->backend == "lfm3-audio" || s->backend == "lfm3_audio") {
        s->backend = "lfm3-audio";
        lfm3_audio_context_params p = lfm3_audio_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->lfm3_audio_ctx = lfm3_audio_init_from_file(model_path, p);
        if (!s->lfm3_audio_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MINI_OMNI2
    if (s->backend == "mini-omni2" || s->backend == "mini_omni2" || s->backend == "miniomni2") {
        mini_omni2_context_params p = mini_omni2_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->mini_omni2_ctx = mini_omni2_init_from_file(model_path, p);
        if (!s->mini_omni2_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_SIDON
    if (s->backend == "sidon") {
        sidon_context_params p = sidon_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->sidon_ctx = sidon_init_from_file(model_path, p);
        if (!s->sidon_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_QWEN3
    // mega-asr ships as Qwen3-ASR-1.7B with a merged robustness LoRA —
    // architecturally identical to qwen3, so it loads through the same
    // dispatch. Same alias set the CLI accepts in
    // examples/cli/crispasr_backend.cpp::resolve_make_fn().
    if (s->backend == "qwen3" || s->backend == "mega-asr" || s->backend == "mega_asr" || s->backend == "megaasr" ||
        s->backend == "raon-speech") {
        qwen3_asr_context_params p = qwen3_asr_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->qwen3_ctx = qwen3_asr_init_from_file(model_path, p);
        if (!s->qwen3_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_HIGGS_STT
    if (s->backend == "higgs-stt" || s->backend == "higgs_stt" || s->backend == "higgs-audio-v3-stt") {
        higgs_stt_context_params p = higgs_stt_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->higgs_ctx = higgs_stt_init_from_file(model_path, p);
        if (!s->higgs_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_COHERE_V2
    if (s->backend == "cohere_v2") {
        cohere_v2_context_params p = cohere_v2_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.word_timestamps = true; // the model's own CTC + word boundary heads
        s->cohere_v2_ctx = cohere_v2_init_from_file(model_path, p);
        if (!s->cohere_v2_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_COHERE
    if (s->backend == "cohere") {
        cohere_context_params p = cohere_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.use_flash = g_open_flash_attn_tls;
        s->cohere_ctx = cohere_init_from_file(model_path, p);
        if (!s->cohere_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_GRANITE
    if (s->backend == "granite" || s->backend == "granite-4.1" || s->backend == "granite-4.1-plus") {
        granite_speech_context_params p = granite_speech_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->granite_ctx = granite_speech_init_from_file(model_path, p);
        if (!s->granite_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_GRANITE_NLE
    if (s->backend == "granite-4.1-nar" || s->backend == "granite-nle" || s->backend == "granite_nle") {
        granite_nle_context_params p = granite_nle_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->granite_nle_ctx = granite_nle_init_from_file(model_path, p);
        if (!s->granite_nle_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_FUNASR
    if (s->backend == "funasr") {
        funasr_context_params p = funasr_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->funasr_ctx = funasr_init_from_file(model_path, p);
        if (!s->funasr_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_PARAFORMER
    if (s->backend == "paraformer") {
        paraformer_context_params p = paraformer_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.flash_attn = g_open_flash_attn_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->paraformer_ctx = paraformer_init_from_file(model_path, p);
        if (!s->paraformer_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_SENSEVOICE
    if (s->backend == "sensevoice") {
        sensevoice_context_params p = sensevoice_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->sensevoice_ctx = sensevoice_init_from_file(model_path, p);
        if (!s->sensevoice_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_CTC
    if (s->backend == "fastconformer-ctc" || s->backend == "canary-ctc") {
        canary_ctc_context_params p = canary_ctc_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = 0;
        s->ctc_ctx = canary_ctc_init_from_file(model_path, p);
        if (!s->ctc_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_VOXTRAL
    if (s->backend == "voxtral") {
        voxtral_context_params p = voxtral_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->voxtral_ctx = voxtral_init_from_file(model_path, p);
        if (!s->voxtral_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_VOXTRAL4B
    if (s->backend == "voxtral4b") {
        voxtral4b_context_params p = voxtral4b_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->voxtral4b_ctx = voxtral4b_init_from_file(model_path, p);
        if (!s->voxtral4b_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_WAV2VEC2
    if (s->backend == "wav2vec2" || s->backend == "hubert" || s->backend == "data2vec") {
        s->wav2vec2_ctx = new wav2vec2_model();
        if (!wav2vec2_load(model_path, *s->wav2vec2_ctx)) {
            delete s->wav2vec2_ctx;
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->backend == "vibevoice" || s->backend == "vibevoice-streaming" || s->backend == "vibevoice-tts" ||
        s->backend == "vibevoice-1.5b" || s->backend == "vibevoice-tts-1.5b" || s->backend == "vibevoice-tts-base") {
        s->backend = "vibevoice";
        vibevoice_context_params p = vibevoice_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->vibevoice_ctx = vibevoice_init_from_file(model_path, p);
        if (!s->vibevoice_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_KUGELAUDIO
    if (s->backend == "kugelaudio" || s->backend == "kugelaudio-tts") {
        s->backend = "kugelaudio";
        kugelaudio_context_params p = kugelaudio_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->kugelaudio_ctx = kugelaudio_init_from_file(model_path, p);
        if (!s->kugelaudio_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_ZONOS
    if (s->backend == "zonos" || s->backend == "zonos-tts") {
        s->backend = "zonos";
        zonos_tts_params p = zonos_tts_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->zonos_ctx = zonos_tts_init_from_file(model_path, p);
        if (!s->zonos_ctx) {
            delete s;
            return nullptr;
        }
        // Auto-discover the DAC codec GGUF as a sibling of the transformer file.
        {
            std::string mp = model_path ? model_path : "";
            auto sep = mp.find_last_of("/\\");
            std::string dir = (sep == std::string::npos) ? std::string(".") : mp.substr(0, sep);
            for (const char* name : {"dac-44khz-f16.gguf", "dac-44khz.gguf", "dac_44khz.gguf"}) {
                std::string cp = dir + "/" + name;
                FILE* f = fopen(cp.c_str(), "rb");
                if (f) {
                    fclose(f);
                    zonos_tts_set_codec_path(s->zonos_ctx, cp.c_str());
                    break;
                }
            }
        }
        return s;
    }
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->backend == "qwen3-tts" || s->backend == "qwen3_tts" || s->backend == "qwen3tts" ||
        s->backend == "qwen3-tts-base" || s->backend == "qwen3-tts-1.7b-base" ||
        s->backend == "qwen3-tts-customvoice" || s->backend == "gwen-tts") {
        qwen3_tts_context_params p = qwen3_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->qwen3_tts_ctx = qwen3_tts_init_from_file(model_path, p);
        if (!s->qwen3_tts_ctx) {
            delete s;
            return nullptr;
        }
        // Codec must be loaded before synthesise. Caller does so via
        // `crispasr_session_set_codec_path` after open.
        return s;
    }
#endif
#ifdef CA_HAVE_MIOTTS
    if (s->backend == "miotts" || s->backend == "mio-tts") {
        miotts_context_params p = miotts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = s->use_gpu;
        p.temperature = 0.8f;
        s->miotts_ctx = miotts_init_from_file(model_path, p);
        if (!s->miotts_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_ZONOS3
    if (s->backend == "zonos3" || s->backend == "zonos3-mini") {
        zonos3_tts_context_params p = zonos3_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = s->use_gpu;
        s->zonos3_ctx = zonos3_tts_init_from_file(model_path, p);
        if (!s->zonos3_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_ARKTTS
    if (s->backend == "arktts" || s->backend == "audio8-tts" || s->backend == "ark-tts") {
        arktts_context_params p = arktts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = s->use_gpu;
        p.temperature = 0.8f;
        s->arktts_ctx = arktts_init_from_file(model_path, p);
        if (!s->arktts_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_PIANO_TRANSCRIPTION
    if (s->backend == "piano-transcription" || s->backend == "piano_transcription") {
        piano_transcription_params p = piano_transcription_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = s->use_gpu;
        s->piano_ctx = piano_transcription_init_from_file(model_path, p);
        if (!s->piano_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_BASIC_PITCH
    if (s->backend == "basic-pitch" || s->backend == "basic_pitch") {
        basic_pitch_params p = basic_pitch_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = s->use_gpu;
        s->basic_pitch_ctx_ = basic_pitch_init_from_file(model_path, p);
        if (!s->basic_pitch_ctx_) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MT3
    if (s->backend == "mt3") {
        mt3_params p = mt3_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = s->use_gpu;
        s->mt3_ctx = mt3_init_from_file(model_path, p);
        if (!s->mt3_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_ONSETS_AND_FRAMES
    if (s->backend == "onsets-and-frames" || s->backend == "onsets_and_frames") {
        onsets_and_frames_params p = onsets_and_frames_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = s->use_gpu;
        s->oaf_ctx = onsets_and_frames_init_from_file(model_path, p);
        if (!s->oaf_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_HFT_TRANSFORMER
    if (s->backend == "hft-transformer" || s->backend == "hft_transformer") {
        hft_transformer_params p = hft_transformer_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = s->use_gpu;
        s->hft_ctx = hft_transformer_init_from_file(model_path, p);
        if (!s->hft_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MOSS_TTS
    if (s->backend == "moss-tts" || s->backend == "moss_tts" || s->backend == "mosstts" ||
        s->backend == "moss-voicegenerator") {
        moss_tts_context_params p = moss_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->moss_tts_ctx = moss_tts_init_from_file(model_path, p);
        if (!s->moss_tts_ctx) {
            delete s;
            return nullptr;
        }
        // Codec loaded via `crispasr_session_set_codec_path` after open.
        return s;
    }
#endif
#ifdef CA_HAVE_MOSS_TTS_LOCAL
    if (s->backend == "moss-tts-local" || s->backend == "moss_tts_local") {
        moss_tts_local_context_params p = moss_tts_local_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->moss_tts_local_ctx = moss_tts_local_init_from_file(model_path, p);
        if (!s->moss_tts_local_ctx) {
            delete s;
            return nullptr;
        }
        // Codec loaded via `crispasr_session_set_codec_path` after open.
        return s;
    }
#endif
#ifdef CA_HAVE_OMNIVOICE
    if (s->backend == "omnivoice" || s->backend == "omnivoice-tts" || s->backend == "omnivoice-singing") {
        omnivoice_context_params p = omnivoice_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        p.seed = g_open_seed_tls;
        s->omnivoice_ctx = omnivoice_init_from_file(model_path, p);
        if (!s->omnivoice_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MEL_BAND_ROFORMER
    // The CLI's --separate dispatcher reads the GGUF arch itself, so
    // mel-band-roformer worked there while being absent from BOTH arch-detect
    // tables and from every session arm -- separation from any binding was
    // htdemucs-only. Multi-surface trap; see docs/contributing.md section 7.
    if (s->backend == "mel-band-roformer" || s->backend == "mel_band_roformer" || s->backend == "melbandroformer" ||
        s->backend == "mbr") {
        mel_band_roformer_params mp = mel_band_roformer_default_params();
        mp.n_threads = s->n_threads;
        // Without this the gates resolve to the legacy CPU path for EVERY
        // binding and server consumer: mel_band_roformer_default_params() sets
        // use_gpu=false, so AUTO never sees a permitted GPU and the fused graph
        // (RTF ~0.076) is unreachable outside the CLI (CPU RTF ~57). This arm
        // was the lone outlier — htdemucs directly below and rvc/omnivoice
        // adjacent all forward the open-time TLS flag, and htdemucs even
        // carries the comment explaining why (crispasr_session has no use_gpu
        // member). Same "encoder gap" shape as the #414 CLI catch.
        mp.use_gpu = g_open_use_gpu_tls;
        s->mbr_ctx = mel_band_roformer_init_from_file(model_path, mp);
        if (!s->mbr_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_SCNET
    if (s->backend == "scnet" || s->backend == "scnet-large") {
        s->backend = "scnet";
        auto mp = scnet_default_params();
        mp.n_threads = s->n_threads;
        mp.use_gpu = g_open_use_gpu_tls;
        mp.shift_seed = g_open_seed_tls;
        // Session has no per-open device field; retain the configured process
        // preference instead of letting the runtime default reset it to GPU 0.
        mp.gpu_device = crispasr_gpu_device_pref_storage();
        s->scnet_ctx = scnet_init_from_file(model_path, mp);
        if (!s->scnet_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MINI_BS_ROFORMER
    if (s->backend == "mini-bs-roformer" || s->backend == "mini_bs_roformer" || s->backend == "mini-bs-roformer-v2.5") {
        auto mp = mini_bs_roformer_default_params();
        mp.n_threads = s->n_threads;
        mp.use_gpu = g_open_use_gpu_tls;
        // Session has no per-open device field; retain the configured process
        // preference instead of letting the runtime default reset it to GPU 0.
        mp.gpu_device = crispasr_gpu_device_pref_storage();
        s->mini_bsr_ctx = mini_bs_roformer_init_from_file(model_path, mp);
        if (!s->mini_bsr_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_VOICE_ISOLATOR
    if (s->backend == "voice-isolator" || s->backend == "voice_isolator") {
        s->backend = "voice-isolator";
        auto vp = voice_isolator_default_params();
        vp.n_threads = s->n_threads;
        vp.use_gpu = g_open_use_gpu_tls;
        vp.gpu_device = crispasr_gpu_device_pref_storage();
        s->vi_ctx = voice_isolator_init_from_file(model_path, vp);
        if (!s->vi_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MT_SIDON
    if (s->backend == "mtsidon" || s->backend == "mt-sidon" || s->backend == "mt_sidon") {
        // The Nemotron-3-Diarization GGUF is looked up next to the model.
        s->backend = "mtsidon";
        auto mp = mt_sidon_default_params();
        mp.n_threads = s->n_threads;
        mp.use_gpu = g_open_use_gpu_tls;
        mp.gpu_device = crispasr_gpu_device_pref_storage();
        s->mts_ctx = mt_sidon_init_from_file(model_path, mp);
        if (!s->mts_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_HTDEMUCS
    if (s->backend == "htdemucs" || s->backend == "demucs") {
        htdemucs_params hp = htdemucs_default_params();
        hp.n_threads = s->n_threads;
        hp.use_gpu = g_open_use_gpu_tls; // crispasr_session has no use_gpu member; use the open-time TLS flag
        s->htdemucs_ctx = htdemucs_init_from_file(model_path, hp);
        if (!s->htdemucs_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_RVC_SVC
    if (s->backend == "rvc" || s->backend == "rvc-svc" || s->backend == "svc") {
        rvc_svc_params p = rvc_svc_default_params();
        p.n_threads = s->n_threads;
        p.use_gpu = g_open_use_gpu_tls;
        s->rvc_ctx = rvc_svc_init_from_file(model_path, p);
        if (!s->rvc_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MEANVC2
    if (s->backend == "meanvc2" || s->backend == "mean-vc2") {
        meanvc2_context_params p = meanvc2_context_default_params();
        p.n_threads = s->n_threads;
        p.use_gpu = g_open_use_gpu_tls;
        s->meanvc2_ctx = meanvc2_init_from_file(model_path, p);
        if (!s->meanvc2_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_TABCNN
    if (s->backend == "tabcnn" || s->backend == "tab" || s->backend == "tablature") {
        s->tabcnn_ctx = tabcnn_init(model_path, s->n_threads);
        if (!s->tabcnn_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_BTC_CHORDS
    if (s->backend == "btc" || s->backend == "btc-chords" || s->backend == "chords") {
        btc_chords_params p = btc_chords_default_params();
        p.n_threads = s->n_threads;
        s->btc_ctx = btc_chords_init_from_file(model_path, p);
        if (!s->btc_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_BEAT_THIS
    if (s->backend == "beat-this" || s->backend == "beatthis" || s->backend == "beats") {
        s->beat_ctx = beat_this_init(model_path, s->n_threads);
        if (!s->beat_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_CREPE
    if (s->backend == "crepe" || s->backend == "crepe-tiny" || s->backend == "crepe-full") {
        s->crepe_ctx = crepe_init(model_path, s->n_threads);
        if (!s->crepe_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_GLMASR
    if (s->backend == "glm-asr" || s->backend == "glmasr" || s->backend == "glm" || s->backend == "glm_asr") {
        glm_asr_context_params p = glm_asr_context_default_params();
        p.n_threads = s->n_threads;
        s->glmasr_ctx = glm_asr_init_from_file(model_path, p);
        if (!s->glmasr_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_KYUTAI
    if (s->backend == "kyutai-stt" || s->backend == "kyutai" || s->backend == "moshi-stt" ||
        s->backend == "kyutai-stt-2.6b") {
        kyutai_stt_context_params p = kyutai_stt_context_default_params();
        p.n_threads = s->n_threads;
        s->kyutai_ctx = kyutai_stt_init_from_file(model_path, p);
        if (!s->kyutai_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_FIRERED
    if (s->backend == "firered-asr" || s->backend == "firered") {
        firered_asr_context_params p = firered_asr_context_default_params();
        p.n_threads = s->n_threads;
        p.use_gpu = g_open_use_gpu_tls;
        s->firered_ctx = firered_asr_init_from_file(model_path, p);
        if (!s->firered_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_HIKARI
    if (s->backend == "hikari") {
        hikari_context_params hp = hikari_context_default_params();
        hp.n_threads = s->n_threads;
        hp.use_gpu = g_open_use_gpu_tls;
        hp.verbosity = 0;
        s->hikari_ctx = hikari_init_from_file(model_path, hp);
        if (!s->hikari_ctx) {
            delete s;
            return nullptr;
        }
        if (s->hikari_refresh_stride >= 0) {
            hikari_set_refresh_stride(s->hikari_ctx, s->hikari_refresh_stride);
        }
        // Without Silero's speech probability the policy's wait penalty never
        // rises and the model hardly emits (en->de on jfk: empty text). Same
        // lookup as the CLI adapter: HIKARI_VAD_MODEL, the file next to the
        // model (where -m auto puts it), else the managed download.
        const char* vad_env = std::getenv("HIKARI_VAD"); // "0" = off, as in the CLI adapter
        if (!(vad_env && vad_env[0] == '0')) {
            std::string vp;
            if (const char* e = std::getenv("HIKARI_VAD_MODEL"))
                vp = e;
            if (vp.empty()) {
                std::string dir = model_path;
                const size_t cut = dir.find_last_of("/\\");
                dir = cut == std::string::npos ? std::string(".") : dir.substr(0, cut);
                const std::string adjacent_vad = dir + "/ggml-silero-v6.2.0.bin";
                if (FILE* f = std::fopen(adjacent_vad.c_str(), "rb")) {
                    std::fclose(f);
                    vp = adjacent_vad;
                } else {
                    vp = crispasr_managed_download("ggml-silero-v6.2.0.bin",
                                                   "https://huggingface.co/ggml-org/whisper-vad/resolve/"
                                                   "9ffd54a1e1ee413ddf265af9913beaf518d1639b/ggml-silero-v6.2.0.bin",
                                                   "", true, "hikari VAD");
                }
            }
            if (!vp.empty()) {
                whisper_vad_context_params vcp = whisper_vad_default_context_params();
                vcp.n_threads = 1;
                s->hikari_vad = whisper_vad_init_from_file_with_params(vp.c_str(), vcp);
                if (s->hikari_vad && !crispasr_silero_enable_context(s->hikari_vad)) {
                    whisper_vad_free(s->hikari_vad);
                    s->hikari_vad = nullptr;
                }
            }
            if (s->hikari_vad)
                hikari_set_speech_prob_fn(
                    s->hikari_ctx,
                    [](const float* x, int n, void* user) -> float {
                        auto* v = static_cast<whisper_vad_context*>(user);
                        if (!whisper_vad_detect_speech_continue(v, x, n))
                            return 0.0f;
                        const int np = whisper_vad_n_probs(v);
                        return np > 0 ? whisper_vad_probs(v)[np - 1] : 0.0f;
                    },
                    s->hikari_vad);
            else
                fprintf(stderr, "crispasr: hikari: no Silero VAD - the model will rarely emit\n");
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MOONSHINE
    if (s->backend == "moonshine") {
        moonshine_init_params mp = {};
        mp.model_path = model_path;
        mp.tokenizer_path = nullptr;
        mp.n_threads = s->n_threads;
        mp.use_gpu = g_open_use_gpu_tls;
        s->moonshine_ctx = moonshine_init_with_params(mp);
        if (!s->moonshine_ctx) {
            delete s;
            return nullptr;
        }
        moonshine_set_pause_split_ms((moonshine_context*)s->moonshine_ctx,
                                     moonshine_default_pause_split_ms(model_path, 0));
        return s;
    }
#endif
#ifdef CRISPASR_HAS_ONNX
    if (s->backend == "moonshine-onnx") {
        s->moonshine_onnx_ctx = moonshine_onnx_open(model_path, s->n_threads);
        if (!s->moonshine_onnx_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MOONSHINE_STREAMING
    if (s->backend == "moonshine-streaming") {
        moonshine_streaming_context_params p = moonshine_streaming_context_default_params();
        p.n_threads = s->n_threads;
        p.use_gpu = g_open_use_gpu_tls;
        s->moonshine_streaming_ctx = moonshine_streaming_init_from_file(model_path, p);
        if (!s->moonshine_streaming_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_GEMMA4_E2B
    if (s->backend == "gemma4-e2b") {
        gemma4_e2b_context_params p = gemma4_e2b_context_default_params();
        p.n_threads = s->n_threads;
        s->gemma4_e2b_ctx = gemma4_e2b_init_from_file(model_path, p);
        if (!s->gemma4_e2b_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_OMNIASR
    if (s->backend.rfind("omniasr", 0) == 0) {
        omniasr_context_params p = omniasr_context_default_params();
        p.n_threads = s->n_threads;
        s->omniasr_ctx = omniasr_init_from_file(model_path, p);
        if (!s->omniasr_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_ORPHEUS
    // The CLI's names. A fine-tune converted by llama.cpp says "llama" in its GGUF, so only the name can bring it here.
    if (s->backend == "orpheus" || s->backend == "orpheus-tts" || s->backend == "orpheus3b" ||
        s->backend.rfind("kartoffel-orpheus", 0) == 0 || s->backend == "kartoffel_orpheus" ||
        s->backend.rfind("lex-au-orpheus", 0) == 0) {
        s->backend = "orpheus";
        orpheus_context_params p = orpheus_context_default_params();
        p.use_gpu = g_open_use_gpu_tls;
        p.verbosity = g_open_verbosity_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->orpheus_ctx = orpheus_init_from_file(model_path, p);
        if (!s->orpheus_ctx) {
            delete s;
            return nullptr;
        }
        orpheus_set_n_threads(s->orpheus_ctx, s->n_threads);
        // SNAC codec must be loaded before synthesise. Caller does so via
        // `crispasr_session_set_codec_path` after open.
        return s;
    }
#endif
#ifdef CA_HAVE_KOKORO
    if (s->backend == "kokoro" || s->backend == "kokoro-tts") {
        s->backend = "kokoro";
        kokoro_context_params p = kokoro_context_default_params();
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->kokoro_ctx = kokoro_init_from_file(model_path, p);
        if (!s->kokoro_ctx) {
            delete s;
            return nullptr;
        }
        kokoro_set_n_threads(s->kokoro_ctx, s->n_threads);
        // Voicepack must be loaded before synthesise. Caller does so via
        // `crispasr_session_set_voice` after open.
        return s;
    }
#endif
#ifdef CA_HAVE_VOXTRAL_TTS
    if (s->backend == "voxtral-tts") {
        voxtral_tts_context_params p = voxtral_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.use_gpu = g_open_use_gpu_tls;
        s->voxtral_tts_ctx = voxtral_tts_init_from_file(model_path, p);
        if (!s->voxtral_tts_ctx) {
            delete s;
            return nullptr;
        }
        // Voice is an optional preset name applied via crispasr_session_set_voice;
        // synthesize() falls back to the default voice when unset.
        return s;
    }
#endif
#ifdef CA_HAVE_CHATTERBOX
    if (s->backend == "chatterbox" || s->backend == "chatterbox-tts" || s->backend == "chatterbox-turbo" ||
        s->backend == "chatterbox_turbo" || s->backend == "chatterbox-nano" || s->backend == "chatterbox_nano" ||
        s->backend == "chatterbox-finnish-nano" || s->backend == "chatterbox_finnish_nano" ||
        s->backend == "kartoffelbox" || s->backend == "kartoffelbox-turbo" || s->backend == "kartoffelbox_turbo" ||
        s->backend == "lahgtna" || s->backend == "lahgtna-chatterbox" || s->backend == "lahgtna-chatterbox-v1") {
        s->backend = "chatterbox";
        chatterbox_context_params p = chatterbox_context_default_params();
        p.n_threads = s->n_threads;
        // Chatterbox's verbosity default is 1 (chatty); honour the user
        // override when set, otherwise keep the upstream "tell me what
        // you're doing" log level so first-time bake users see progress.
        p.verbosity = g_open_verbosity_tls > 0 ? g_open_verbosity_tls : 1;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->chatterbox_ctx = chatterbox_init_from_file(model_path, p);
        if (!s->chatterbox_ctx) {
            delete s;
            return nullptr;
        }
        // S3Gen GGUF must be loaded via crispasr_session_set_s3gen_path
        return s;
    }
#endif
#ifdef CA_HAVE_BANANAMIND_TTS
    if (s->backend == "bananamind-tts" || s->backend == "bananamind_tts" || s->backend == "bananamind" ||
        s->backend == "banana-tts") {
        s->backend = "bananamind-tts";
        bananamind_tts_params p = bananamind_tts_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->bananamind_tts_ctx = bananamind_tts_init_from_file(model_path, p);
        if (!s->bananamind_tts_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_TADA
    if (s->backend == "tada" || s->backend == "tada-tts" || s->backend == "tada-1b" || s->backend == "tada-tts-1b" ||
        s->backend == "tada-3b" || s->backend == "tada-3b-ml") {
        s->backend = "tada";
        tada_context_params p = tada_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls > 0 ? g_open_verbosity_tls : 1;
        p.use_gpu = g_open_use_gpu_tls;
        // num_acoustic_candidates INHERITS the library default (1) from
        // tada_context_default_params() above — do NOT re-hardcode it here. The
        // upstream default is 1; a redundant override is exactly how #192 shipped
        // a 4 (best-of-N with the reconstruction scorer mangles "…four hours" →
        // "…and forth"). Keeping a single source of truth means the defaults-audit
        // test (which checks the library default) also guards this path. Opt in
        // to >1 with TADA_NUM_CANDIDATES for A/B only.
        if (const char* env = crispasr_env::get("CRISPASR_TADA_NUM_CANDIDATES"); env && *env) {
            int n = atoi(env);
            if (n >= 1)
                p.num_acoustic_candidates = n;
        }
        // Talker text-decoder sampling — mirror the CLI: sample by default with
        // upstream InferenceOptions values so bindings/server don't loop or
        // hallucinate (#197). Honour the same env overrides.
        p.text_do_sample = true;
        if (const char* e = crispasr_env::get("CRISPASR_TADA_DO_SAMPLE"); e && *e)
            p.text_do_sample = !(e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N');
        if (const char* e = crispasr_env::get("CRISPASR_TADA_TEMPERATURE"); e && *e)
            p.temperature = (float)atof(e);
        if (const char* e = crispasr_env::get("CRISPASR_TADA_TOP_P"); e && *e)
            p.text_top_p = (float)atof(e);
        if (const char* e = crispasr_env::get("CRISPASR_TADA_TOP_K"); e && *e)
            p.text_top_k = atoi(e);
        if (const char* e = crispasr_env::get("CRISPASR_TADA_REPETITION_PENALTY"); e && *e)
            p.text_repetition_penalty = (float)atof(e);
        s->tada_ctx = tada_init_from_file(model_path, p);
        if (!s->tada_ctx) {
            fprintf(stderr, "crispasr: failed to init tada from '%s'\n", model_path);
            delete s;
            return nullptr;
        }
        // TADA codec must be loaded before synthesise. Caller does so via
        // `crispasr_session_set_codec_path` after open.
        return s;
    }
#endif
#ifdef CA_HAVE_OUTETTS
    if (s->backend == "outetts" || s->backend == "oute-tts" || s->backend == "oute_tts") {
        s->backend = "outetts";
        outetts_context_params p = outetts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        p.temperature = (g_open_temperature_tls > 0.0f) ? g_open_temperature_tls : 0.4f;
        p.seed = g_open_seed_tls;
        s->outetts_ctx = outetts_init_from_file(model_path, p);
        if (!s->outetts_ctx) {
            delete s;
            return nullptr;
        }
        // WavTokenizer codec set via crispasr_session_set_companion_path
        // or auto-discovered as sibling wavtokenizer-decoder-f16.gguf
        {
            std::string dir(model_path);
            auto sep = dir.find_last_of("/\\");
            if (sep != std::string::npos)
                dir.resize(sep);
            else
                dir = ".";
            const char* names[] = {"wavtokenizer-decoder-f16.gguf", "wavtokenizer-decoder.gguf"};
            for (const char* n : names) {
                std::string cp = dir + "/" + n;
                FILE* f = fopen(cp.c_str(), "rb");
                if (f) {
                    fclose(f);
                    outetts_set_codec_path(s->outetts_ctx, cp.c_str());
                    break;
                }
            }
        }
        return s;
    }
#endif
#ifdef CA_HAVE_CSM
    if (s->backend == "csm" || s->backend == "csm-tts" || s->backend == "sesame" || s->backend == "sesame-csm") {
        s->backend = "csm";
        csm_tts_context_params p = csm_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->csm_tts_ctx = csm_tts_init_from_file(model_path, p);
        if (!s->csm_tts_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_DIA
    if (s->backend == "dia" || s->backend == "dia-tts" || s->backend == "dia-1.6b" || s->backend == "dia_tts") {
        s->backend = "dia";
        dia_tts_context_params p = dia_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->dia_tts_ctx = dia_tts_init_from_file(model_path, p);
        if (!s->dia_tts_ctx) {
            delete s;
            return nullptr;
        }
        // Resolve the DAC codec — the common case is the codec GGUF sitting next
        // to the model. (The CLI additionally resolves the registry companion;
        // callers wanting a custom codec can extend with a set_codec_path ABI.)
        {
            std::string mp = model_path ? model_path : "";
            auto sep = mp.find_last_of("/\\");
            std::string dir = (sep == std::string::npos) ? std::string(".") : mp.substr(0, sep);
            for (const char* name : {"dac-44khz-f16.gguf", "dac-44khz.gguf", "dac_44khz.gguf", "dia-dac-44khz.gguf"}) {
                std::string cp = dir + "/" + name;
                FILE* f = fopen(cp.c_str(), "rb");
                if (f) {
                    fclose(f);
                    dia_tts_set_codec_path(s->dia_tts_ctx, cp.c_str());
                    break;
                }
            }
        }
        return s;
    }
#endif
#ifdef CA_HAVE_DOTS_TTS
    if (s->backend == "dots" || s->backend == "dots-tts" || s->backend == "dots_tts" || s->backend == "dots.tts") {
        s->backend = "dots-tts";
        dots_tts_context_params p = dots_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.temperature = (g_open_temperature_tls > 0.0f) ? g_open_temperature_tls : 0.7f;
        p.seed = g_open_seed_tls;
        s->dots_tts_ctx = dots_tts_init_from_file(model_path, p);
        if (!s->dots_tts_ctx) {
            delete s;
            return nullptr;
        }
        // Auto-resolve vocoder + speaker-encoder GGUFs next to the model. The
        // speaker encoder is optional (only needed for voice cloning via
        // crispasr_session_set_voice); load it eagerly so set_voice just applies
        // the reference WAV.
        {
            std::string mp = model_path ? model_path : "";
            auto sep = mp.find_last_of("/\\");
            std::string dir = (sep == std::string::npos) ? std::string(".") : mp.substr(0, sep);
            for (const char* name :
                 {"dots-tts-soar-vocoder-f16.gguf", "dots-tts-vocoder-f16.gguf", "dots-tts-vocoder.gguf"}) {
                std::string cp = dir + "/" + name;
                FILE* f = fopen(cp.c_str(), "rb");
                if (f) {
                    fclose(f);
                    dots_tts_set_vocoder_path(s->dots_tts_ctx, cp.c_str());
                    break;
                }
            }
            for (const char* name : {"dots-tts-soar-spk-f16.gguf", "dots-tts-soar-spk.gguf", "dots-tts-spk-f16.gguf"}) {
                std::string cp = dir + "/" + name;
                FILE* f = fopen(cp.c_str(), "rb");
                if (f) {
                    fclose(f);
                    dots_tts_set_speaker_path(s->dots_tts_ctx, cp.c_str());
                    break;
                }
            }
        }
        return s;
    }
#endif
#ifdef CA_HAVE_FIREREDTTS3
    if (s->backend == "fireredtts3" || s->backend == "fireredtts3-tts" || s->backend == "firered-tts3") {
        s->backend = "fireredtts3";
        fireredtts3_tts_context_params p = fireredtts3_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.seed = g_open_seed_tls;
        s->fireredtts3_ctx = fireredtts3_tts_init_from_file(model_path, p);
        if (!s->fireredtts3_ctx) {
            delete s;
            return nullptr;
        }
        // RedAE + CAM++ companion is required for synthesis; auto-resolve a
        // sibling GGUF next to the model.
        {
            std::string mp = model_path ? model_path : "";
            auto sep = mp.find_last_of("/\\");
            std::string dir = (sep == std::string::npos) ? std::string(".") : mp.substr(0, sep);
            for (const char* name : {"fireredtts3-redae-f16.gguf", "fireredtts3-redae-q8_0.gguf",
                                     "fireredtts3-redae-q4_k.gguf", "fireredtts3-redae.gguf"}) {
                std::string cp = dir + "/" + name;
                FILE* f = fopen(cp.c_str(), "rb");
                if (f) {
                    fclose(f);
                    fireredtts3_tts_set_redae_path(s->fireredtts3_ctx, cp.c_str());
                    break;
                }
            }
        }
        return s;
    }
#endif
#ifdef CA_HAVE_BT2_TTS
    if (s->backend == "bt2-tts" || s->backend == "bt2" || s->backend == "bt2tts" || s->backend == "breeze-tts-2" ||
        s->backend == "breeze_tts_2" || s->backend == "breeze-tts2") {
        s->backend = "bt2-tts";
        auto cp = breeze_tts_2_context_default_params();
        cp.n_threads = s->n_threads;
        cp.verbosity = g_open_verbosity_tls;
        cp.use_gpu = g_open_use_gpu_tls;
        cp.seed = g_open_seed_tls;
        if (g_open_temperature_tls > 0.0f)
            cp.temperature = g_open_temperature_tls;
        // Resolve the codec BEFORE the model load, mirroring the CLI adapter:
        // without it the runtime still produces CODES but no audio, and
        // discovering that after a multi-second load is the worse failure.
        std::string bt2_codec;
        {
            std::string dir = model_path;
            const size_t sep = dir.find_last_of("/\\");
            if (sep != std::string::npos)
                dir.resize(sep);
            else
                dir = ".";
            for (const char* n : {"qwen3-tts-tokenizer-12hz.gguf", "qwen3-tts-tokenizer-12hz-f16.gguf"}) {
                std::string cand = dir + "/" + n;
                FILE* f = fopen(cand.c_str(), "rb");
                if (f) {
                    fclose(f);
                    bt2_codec = cand;
                    break;
                }
            }
        }
        if (!bt2_codec.empty())
            cp.codec_path = bt2_codec.c_str();
        s->bt2_ctx = breeze_tts_2_init_from_file(model_path, cp);
        if (!s->bt2_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_CONFUCIUS4_TTS
    if (s->backend == "confucius4-tts" || s->backend == "confucius4_tts" || s->backend == "confucius4") {
        s->backend = "confucius4-tts";
        confucius4_tts_params p = confucius4_tts_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        if (g_open_temperature_tls > 0.0f)
            p.temperature = g_open_temperature_tls;
        p.seed = g_open_seed_tls;
        s->confucius4_ctx = confucius4_tts_init_from_file(model_path, p);
        if (!s->confucius4_ctx) {
            delete s;
            return nullptr;
        }
        // Auto-resolve the S2A + BigVGAN companions next to the model (the
        // registry downloads them as siblings of the T2S).
        {
            std::string mp = model_path ? model_path : "";
            auto sep = mp.find_last_of("/\\");
            std::string dir = (sep == std::string::npos) ? std::string(".") : mp.substr(0, sep);
            for (const char* name :
                 {"confucius4-tts-s2a-q4_k.gguf", "confucius4-tts-s2a-q8_0.gguf", "confucius4-tts-s2a-f16.gguf"}) {
                std::string cp = dir + "/" + name;
                FILE* f = fopen(cp.c_str(), "rb");
                if (f) {
                    fclose(f);
                    confucius4_tts_set_s2a_path(s->confucius4_ctx, cp.c_str());
                    break;
                }
            }
            for (const char* name : {"confucius4-tts-bigvgan-22k-f16.gguf", "confucius4-tts-bigvgan-22k-q8_0.gguf"}) {
                std::string cp = dir + "/" + name;
                FILE* f = fopen(cp.c_str(), "rb");
                if (f) {
                    fclose(f);
                    confucius4_tts_set_vocoder_path(s->confucius4_ctx, cp.c_str());
                    break;
                }
            }
            for (const char* name : {"confucius4-tts-w2v-f16.gguf", "confucius4-tts-w2v-q8_0.gguf"}) {
                std::string cp = dir + "/" + name;
                FILE* f = fopen(cp.c_str(), "rb");
                if (f) {
                    fclose(f);
                    confucius4_tts_set_w2v_path(s->confucius4_ctx, cp.c_str());
                    break;
                }
            }
        }
        return s;
    }
#endif
#ifdef CA_HAVE_POCKET
    if (s->backend == "pocket-tts" || s->backend == "pocket_tts" || s->backend == "pocket" ||
        s->backend == "pocket-tts-de" || s->backend == "pocket-tts-es" || s->backend == "pocket-tts-it" ||
        s->backend == "pocket-tts-pt" || s->backend == "pocket-tts-fr" || s->backend == "phonon-31m-en" ||
        s->backend == "phonon-tts") {
        s->backend = "pocket-tts";
        pocket_tts_context_params p = pocket_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->pocket_tts_ctx = pocket_tts_init_from_file(model_path, p);
        if (!s->pocket_tts_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_POKKA
    if (s->backend == "pokka-tts" || s->backend == "pokka" || s->backend == "pokka_tts" || s->backend == "pokka-mini") {
        s->backend = "pokka-tts";
        pokka_tts_context_params p = pokka_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->pokka_tts_ctx = pokka_tts_init_from_file(model_path, p);
        if (!s->pokka_tts_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_FASTPITCH
    if (s->backend == "fastpitch" || s->backend == "fastpitch-tts" || s->backend == "fastpitch_tts") {
        s->backend = "fastpitch";
        fastpitch_tts_params p = fastpitch_tts_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->fastpitch_ctx = fastpitch_tts_init_from_file(model_path, p);
        if (!s->fastpitch_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CRISPASR_HAVE_MMS_GRC
    if (s->backend == "mms-grc") {
        s->mms_grc_ctx = mms_grc_init_from_file(model_path);
        if (!s->mms_grc_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_TINY_VOCA
    if (s->backend == "tiny-voca" || s->backend == "tiny-voca-tts" || s->backend == "tiny_voca" ||
        s->backend == "tinyvoca") {
        s->backend = "tiny-voca";
        tiny_voca_params p = tiny_voca_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->tiny_voca_ctx = tiny_voca_init_from_file(model_path, p);
        if (!s->tiny_voca_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_SPEECHT5
    if (s->backend == "speecht5" || s->backend == "speecht5-tts" || s->backend == "speecht5_tts") {
        s->backend = "speecht5";
        speecht5_tts_params p = speecht5_tts_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->speecht5_ctx = speecht5_tts_init(model_path, p);
        if (!s->speecht5_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_BARK
    if (s->backend == "bark" || s->backend == "bark-tts" || s->backend == "bark_tts") {
        s->backend = "bark";
        bark_context_params p = bark_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->bark_ctx = bark_init_from_file(model_path, p);
        if (!s->bark_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_PARLER_TTS
    if (s->backend == "parler-tts" || s->backend == "parler_tts" || s->backend == "parler" ||
        s->backend == "parlertts") {
        s->backend = "parler-tts";
        parler_tts_context_params p = parler_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        // Parler requires stochastic sampling (temp=1.0); greedy is degenerate
        p.temperature = (g_open_temperature_tls > 0.0f) ? g_open_temperature_tls : 1.0f;
        p.seed = g_open_seed_tls;
        s->parler_tts_ctx = parler_tts_init_from_file(model_path, p);
        if (!s->parler_tts_ctx) {
            delete s;
            return nullptr;
        }
        // Set default voice description (user overrides via set_instruct)
        s->parler_description = "A female speaker delivers her words at a moderate pace "
                                "with a clear and natural tone in a quiet environment.";
        parler_tts_set_description(s->parler_tts_ctx, s->parler_description.c_str());
        return s;
    }
#endif
#ifdef CA_HAVE_VOXCPM2
    if (s->backend == "voxcpm2-tts" || s->backend == "voxcpm2" || s->backend == "voxcpm2_tts") {
        s->backend = "voxcpm2-tts";
        voxcpm2_context_params p = voxcpm2_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->voxcpm2_ctx = voxcpm2_init_from_file(model_path, p);
        if (!s->voxcpm2_ctx) {
            delete s;
            return nullptr;
        }
        // Zero-shot synthesis works immediately; voice cloning kicks in
        // when a 16 kHz reference is supplied via
        // crispasr_session_set_voice (decoded from a WAV there).
        return s;
    }
#endif
#ifdef CA_HAVE_VOXCPM2_VAE
    if (s->backend == "voxcpm2-vae" || s->backend == "voxcpm2_vae" || s->backend == "voxcpm2-upscaler") {
        s->backend = "voxcpm2-vae";
        voxcpm2_vae_context_params p = voxcpm2_vae_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->voxcpm2_vae_ctx = voxcpm2_vae_init_from_file(model_path, p);
        if (!s->voxcpm2_vae_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_COSYVOICE3
    // `cosyvoice3-tts-rl` names the same engine with upstream's RL talker
    // checkpoint; only the LLM GGUF differs, so it collapses to one backend
    // here exactly like the other aliases (#334).
    if (s->backend == "cosyvoice3-tts" || s->backend == "cosyvoice3" || s->backend == "cosyvoice3-llm" ||
        s->backend == "cosyvoice3-tts-rl" || s->backend == "cosyvoice3-rl") {
        s->backend = "cosyvoice3-tts";
        cosyvoice3_tts_context_params p = cosyvoice3_tts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        // CV3 greedy decode (temperature 0) falls into a documented
        // silent_tokens loop within ~5 AR steps and emits silence; the RAS
        // sampler needs temperature > 0. Honour the session temperature when
        // set, else fall back to 0.8 (mirrors the CLI's 0->0.8 default). The
        // library default stays 0.0 (greedy) for diff-harness byte-parity;
        // hardcoding 0.8 here silently ignored crispasr_session_set_temperature.
        p.temperature = (g_open_temperature_tls > 0.0f) ? g_open_temperature_tls : 0.8f;
        s->cosyvoice3_ctx = cosyvoice3_tts_init_from_file(model_path, p);
        if (!s->cosyvoice3_ctx) {
            delete s;
            return nullptr;
        }
        // Companion GGUFs auto-discover as siblings of the LLM (or via
        // COSYVOICE3_*_PATH env vars). flow/hift/voices are required;
        // s3tok+campplus are optional (enable native arbitrary-WAV cloning).
        std::string cv3_dir = model_path;
        {
            auto sep = cv3_dir.find_last_of("/\\");
            cv3_dir = (sep == std::string::npos) ? std::string(".") : cv3_dir.substr(0, sep);
        }
        auto cv3_exists = [](const std::string& q) {
            FILE* f = std::fopen(q.c_str(), "rb");
            if (f) {
                std::fclose(f);
                return true;
            }
            return false;
        };
        auto cv3_sib = [&](const char* env, std::initializer_list<const char*> names) -> std::string {
            if (env) {
                const char* e = std::getenv(env);
                if (e && *e)
                    return e;
            }
            for (const char* n : names) {
                std::string q = cv3_dir + "/" + n;
                if (cv3_exists(q))
                    return q;
            }
            return "";
        };
        std::string cv3_flow = cv3_sib(
            "COSYVOICE3_FLOW_PATH", {"cosyvoice3-flow-f16.gguf", "cosyvoice3-flow-q8_0.gguf", "cosyvoice3-flow.gguf"});
        std::string cv3_hift = cv3_sib("COSYVOICE3_HIFT_PATH", {"cosyvoice3-hift-f16.gguf", "cosyvoice3-hift.gguf"});
        std::string cv3_voices = cv3_sib("COSYVOICE3_VOICES_PATH", {"cosyvoice3-voices.gguf", "voices.gguf"});
        std::string cv3_camp =
            cv3_sib("COSYVOICE3_CAMPPLUS_PATH", {"cosyvoice3-campplus-f16.gguf", "cosyvoice3-campplus.gguf"});
        std::string cv3_s3tok =
            cv3_sib(nullptr, {"cosyvoice3-s3tok-f16.gguf", "cosyvoice3-s3tok-q4_k.gguf", "cosyvoice3-s3tok.gguf"});
        if (cv3_flow.empty() || cosyvoice3_tts_init_flow_from_file(s->cosyvoice3_ctx, cv3_flow.c_str()) != 0 ||
            cv3_hift.empty() || cosyvoice3_tts_init_hift_from_file(s->cosyvoice3_ctx, cv3_hift.c_str()) != 0 ||
            cv3_voices.empty() || cosyvoice3_tts_init_voices_from_file(s->cosyvoice3_ctx, cv3_voices.c_str()) != 0) {
            cosyvoice3_tts_free(s->cosyvoice3_ctx);
            delete s;
            return nullptr;
        }
        s->cosyvoice3_camp_path = std::move(cv3_camp);
        s->cosyvoice3_s3tok_path = std::move(cv3_s3tok);
        s->cosyvoice3_voices_path = std::move(cv3_voices);
        return s;
    }
#endif
#ifdef CA_HAVE_INDEXTTS
    if (s->backend == "indextts" || s->backend == "indextts-1.5") {
        s->backend = "indextts";
        indextts_context_params p = indextts_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->indextts_ctx = indextts_init_from_file(model_path, p);
        if (!s->indextts_ctx) {
            delete s;
            return nullptr;
        }
        // BigVGAN vocoder (indextts-bigvgan) MUST be loaded before the
        // first synthesize — caller does so via
        // crispasr_session_set_codec_path. The cloning reference (24 kHz)
        // is supplied via crispasr_session_set_voice.
        return s;
    }
#endif
#ifdef CA_HAVE_F5TTS
    // raon / raon-1b: Raon-OpenTTS rides the f5-tts runtime (#387). The CLI
    // factory accepts both names; the session did not, so an explicit
    // open(..., "raon") from a binding returned null.
    if (s->backend == "f5-tts" || s->backend == "f5tts" || s->backend == "f5" || s->backend == "raon" ||
        s->backend == "raon-1b") {
        s->backend = "f5-tts";
        f5_tts_params p = f5_tts_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        // Honour the session seed when set; else keep f5's deterministic
        // default of 42 (0 = non-deterministic in f5_tts). Hardcoding 42
        // silently ignored crispasr_session's seed for f5-tts only.
        p.seed = (g_open_seed_tls != 0) ? (int)g_open_seed_tls : 42;
        s->f5tts_ctx = f5_tts_init_from_file(model_path, p);
        if (!s->f5tts_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_IRODORI_TTS
    if (s->backend == "irodori-tts" || s->backend == "irodori_tts" || s->backend == "irodori") {
        s->backend = "irodori-tts";
        irodori_tts_params p = irodori_tts_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->irodori_ctx = irodori_tts_init_from_file(model_path, p);
        if (!s->irodori_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_SUPERTONIC
    if (s->backend == "supertonic" || s->backend == "supertonic-tts" || s->backend == "supertonic_tts" ||
        s->backend == "supertonic3" || s->backend == "supertonic-3") {
        s->backend = "supertonic";
        supertonic_context_params p = supertonic_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->supertonic_ctx = supertonic_init_from_file(model_path, p);
        if (!s->supertonic_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_PIPER
    if (s->backend == "piper" || s->backend == "piper-tts") {
        s->backend = "piper";
        piper_tts_params p = piper_tts_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->piper_ctx = piper_tts_init_from_file(model_path, p);
        if (!s->piper_ctx) {
            delete s;
            return nullptr;
        }
        // Single-file VITS: the phoneme-id map and the default espeak
        // voice are baked into the GGUF, so it synthesises immediately
        // after open — no codec / voice companion required.
        return s;
    }
#endif
#ifdef CA_HAVE_MELOTTS
    if (s->backend == "melotts" || s->backend == "melo-tts" || s->backend == "melo") {
        s->backend = "melotts";
        melotts_params p = melotts_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->melotts_ctx = melotts_init_from_file(model_path, p);
        if (!s->melotts_ctx) {
            delete s;
            return nullptr;
        }
        // Try to load BERT companion from MELOTTS_BERT env var or
        // bert-base-uncased.gguf next to the model.
        {
            const char* bert_env = crispasr_env::get("CRISPASR_MELOTTS_BERT");
            std::string bert_path;
            if (bert_env && *bert_env) {
                bert_path = bert_env;
            } else {
                std::string mp = model_path;
                size_t sep = mp.find_last_of("/\\");
                std::string dir = (sep != std::string::npos) ? mp.substr(0, sep + 1) : "./";
                std::string candidate = dir + "bert-base-uncased.gguf";
                FILE* test = fopen(candidate.c_str(), "rb");
                if (test) {
                    fclose(test);
                    bert_path = candidate;
                }
            }
            if (!bert_path.empty())
                melotts_load_bert(s->melotts_ctx, bert_path.c_str());
        }
        return s;
    }
#endif
#ifdef CA_HAVE_M2M100
    if (s->backend == "m2m100" || s->backend == "m2m-100" || s->backend == "translate" ||
        s->backend == "m2m100-wmt21" || s->backend == "marian" || s->backend == "opus-mt") {
        // WMT21 Dense (24-wide) shares m2m100's runtime — m2m100.cpp
        // supports facebook/m2m100_418M, m2m100_1.2B AND wmt21-dense-24-wide,
        // and WMT21 GGUFs carry the `m2m100` architecture. The catalogue
        // tags them backend="m2m100-wmt21" (direction picked from the
        // model's prefix at translate time), so accept that string and
        // normalise to the shared m2m100 context. MarianMT / Opus-MT GGUFs
        // (architecture `marian`) run through the same context too; the
        // runtime branches on the GGUF, so the name is kept only for display.
        const bool want_marian = s->backend == "marian" || s->backend == "opus-mt";
        s->backend = want_marian ? "marian" : "m2m100";
        m2m100_context_params p = m2m100_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = 1;
        p.use_gpu = g_open_use_gpu_tls;
        s->m2m100_ctx = m2m100_init_from_file(model_path, p);
        if (!s->m2m100_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_T5_TRANSLATE
    if (s->backend == "madlad" || s->backend == "t5") {
        // MADLAD-400 (google/madlad400-3b-mt) is a T5 translator — GGUFs
        // carry arch="t5". Target language is selected via a "<2xx> " tag
        // prepended to the source at translate time (see
        // crispasr_session_translate_text).
        s->backend = "madlad";
        t5_translate_context_params p = t5_translate_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->t5_translate_ctx = t5_translate_init_from_file(model_path, p);
        if (!s->t5_translate_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MIMO_ASR
    if (s->backend == "mimo-asr" || s->backend == "mimo_asr" || s->backend == "mimo") {
        s->backend = "mimo-asr";
        mimo_asr_context_params p = mimo_asr_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->mimo_asr_ctx = mimo_asr_init_from_file(model_path, p);
        if (!s->mimo_asr_ctx) {
            delete s;
            return nullptr;
        }
        // mimo_tokenizer companion must be loaded before transcribe.
        // Caller does so via `crispasr_session_set_codec_path` after open
        // (we route the tokenizer through that setter — same shape as
        // qwen3-tts/orpheus's codec companion).
        return s;
    }
#endif
#ifdef CA_HAVE_ARK_ASR
    if (s->backend == "ark-asr" || s->backend == "ark_asr" || s->backend == "arkasr" || s->backend == "ark") {
        s->backend = "ark-asr";
        ark_asr_context_params p = ark_asr_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->ark_asr_ctx = ark_asr_init_from_file(model_path, p);
        if (!s->ark_asr_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MOSS_AUDIO
    if (s->backend == "moss-audio" || s->backend == "moss_audio" || s->backend == "mossaudio") {
        s->backend = "moss-audio";
        moss_audio_context_params p = moss_audio_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->moss_audio_ctx = moss_audio_init_from_file(model_path, p);
        if (!s->moss_audio_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_HOJO_ASR
    if (s->backend == "hojo-asr" || s->backend == "hojo_asr" || s->backend == "hojo") {
        s->backend = "hojo-asr";
        hojo_asr_context_params p = hojo_asr_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->hojo_asr_ctx = hojo_asr_init_from_file(model_path, p);
        if (!s->hojo_asr_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MOSS_TRANSCRIBE
    if (s->backend == "moss-transcribe" || s->backend == "moss_transcribe" || s->backend == "mosstranscribe") {
        s->backend = "moss-transcribe";
        moss_transcribe_context_params p = moss_transcribe_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->moss_transcribe_ctx = moss_transcribe_init_from_file(model_path, p);
        if (!s->moss_transcribe_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_JAIS_ASR
    if (s->backend == "jais-asr" || s->backend == "jais_asr" || s->backend == "jais") {
        s->backend = "jais-asr";
        jais_asr_context_params p = jais_asr_context_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->jais_asr_ctx = jais_asr_init_from_file(model_path, p);
        if (!s->jais_asr_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_MOSS_DIARIZE
    if (s->backend == "moss-diarize" || s->backend == "moss_diarize" || s->backend == "moss-transcribe-diarize" ||
        s->backend == "moss_transcribe_diarize") {
        s->backend = "moss-diarize";
        moss_diarize_params p = moss_diarize_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        s->moss_diarize_ctx = moss_diarize_init_from_file(model_path, p);
        if (!s->moss_diarize_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif
#ifdef CA_HAVE_DOTS_SCRIBE
    if (s->backend == "dots-scribe" || s->backend == "dots_scribe" || s->backend == "dots.scribe" ||
        s->backend == "dots-scribe-mini" || s->backend == "dots.scribe-mini") {
        s->backend = "dots-scribe";
        dots_scribe_params p = dots_scribe_default_params();
        p.n_threads = s->n_threads;
        p.verbosity = g_open_verbosity_tls;
        p.use_gpu = g_open_use_gpu_tls;
        p.flash_attn = g_open_flash_attn_tls;
        s->dots_scribe_ctx = dots_scribe_init_from_file(model_path, p);
        if (!s->dots_scribe_ctx) {
            delete s;
            return nullptr;
        }
        return s;
    }
#endif

    // Not a runtime of its own, or one this build lacks.
    delete s;

    // The model registry has a name for each published variant ("bananamind-tts-de"), more than the list above. The
    // GGUF says which runtime such a model needs.
    CrispasrRegistryEntry entry;
    char detected[64] = {0};
    if (crispasr_registry_lookup(backend_name, entry) &&
        crispasr_detect_backend_from_gguf(model_path, detected, (int)sizeof(detected)) > 0 &&
        core_backend::canonical_runtime_name(detected) != core_backend::canonical_runtime_name(backend_name))
        return crispasr_session_open_explicit(model_path, detected, n_threads);
    return nullptr;
}

CA_EXPORT crispasr_session* crispasr_session_open(const char* model_path, int n_threads) {
    if (!model_path)
        return nullptr;
    if (crispasr_tinyasr::Model::matches(model_path))
        return crispasr_session_open_explicit(model_path, "tinyasr", n_threads);
#ifdef CRISPASR_HAS_ONNX
    if (moonshine_onnx_is_model(model_path))
        return crispasr_session_open_explicit(model_path, "moonshine-onnx", n_threads);
#endif
    char detected[64] = {0};
    if (crispasr_detect_backend_from_gguf(model_path, detected, (int)sizeof(detected)) <= 0) {
        // GGUF detection failed — check if this is a whisper GGML file
        // (magic "lmgg" or "ggjt"). Whisper models use the legacy GGML
        // format, not GGUF.
        FILE* f = fopen(model_path, "rb");
        if (f) {
            char magic[4] = {0};
            if (fread(magic, 1, 4, f) == 4 && (memcmp(magic, "lmgg", 4) == 0 || memcmp(magic, "ggjt", 4) == 0)) {
                snprintf(detected, sizeof(detected), "whisper");
            }
            fclose(f);
        }
        if (detected[0] == '\0')
            return nullptr;
    }
    return crispasr_session_open_explicit(model_path, detected, n_threads);
}

// ─────────────────────────────────────────────────────────────────
// Open with explicit runtime params (CrispASR 0.6.1, extended 0.6.2).
//
// Layout-stable struct via a leading version int — host languages
// can extend by reading the version field and skipping unknown
// trailing bytes. v2 (0.6.2) adds `flash_attn` and `n_gpu_layers`
// in the v1 reserved padding; v1 callers see those fields as zero
// (which is interpreted as "use defaults" — flash_attn defaults
// true, n_gpu_layers defaults -1).
//
// `backend` may be "" / NULL to delegate to GGUF arch detection
// (same path as `crispasr_session_open`).
// ─────────────────────────────────────────────────────────────────

// Issue #214 — process-global GPU backend preference. Call before any
// session open to force a specific GPU backend (e.g. "vulkan" when both
// CUDA and Vulkan are compiled in).
CA_EXPORT void crispasr_set_gpu_backend(const char* name) {
    crispasr_set_gpu_backend_pref(name);
}

struct crispasr_open_params_v1 {
    int abi_version; // = 1 or 2
    int n_threads;
    int use_gpu;   // 0 = CPU only, non-zero = GPU when available
    int verbosity; // 0 = silent, 1+ = chatty
    // ── v2 (0.6.2) additions ───────────────────────────────────────
    // Set abi_version >= 2 to opt into these fields. v1 callers
    // get the historical defaults.
    int flash_attn;   // 0 = off, non-zero = on (default on)
    int n_gpu_layers; // -1 = max, 0 = CPU-only LLM, >0 = bound
    int reserved[6];  // future-compat padding (was 8 in v1; -2 here)
};

CA_EXPORT crispasr_session* crispasr_session_open_with_params(const char* model_path, const char* backend_name,
                                                              const crispasr_open_params_v1* params) {
    if (!model_path)
        return nullptr;

    // Default values mirror the pre-0.6.1 behaviour so a NULL params
    // (or one whose version we don't recognise yet) lands you in the
    // same place crispasr_session_open does.
    int n_threads = 4;
    bool use_gpu = true;
    int verbosity = 0;
    bool flash_attn = true;
    int n_gpu_layers = -1;
    if (params && params->abi_version >= 1) {
        n_threads = params->n_threads > 0 ? params->n_threads : 4;
        use_gpu = params->use_gpu != 0;
        verbosity = params->verbosity;
        if (params->abi_version >= 2) {
            // v2 fields: 0 in flash_attn means "explicitly off"; we
            // can't distinguish "v1 caller, struct memset to 0" from
            // "v2 caller, asked for off". The version gate above is
            // the disambiguator — only read these when v2.
            flash_attn = params->flash_attn != 0;
            n_gpu_layers = params->n_gpu_layers;
        }
    }

    // Stash the runtime overrides for the duration of the open call.
    // Reset on the way out so subsequent calls that don't pass params
    // see the static defaults again. RAII would be tidier but the
    // function has multiple early-return paths through delete-and-fail
    // and this scoped pair is the simplest correct shape.
    const bool prev_use_gpu = g_open_use_gpu_tls;
    const int prev_verbosity = g_open_verbosity_tls;
    const bool prev_flash_attn = g_open_flash_attn_tls;
    const int prev_n_gpu_layers = g_open_n_gpu_layers_tls;
    g_open_use_gpu_tls = use_gpu;
    g_open_verbosity_tls = verbosity;
    g_open_flash_attn_tls = flash_attn;
    g_open_n_gpu_layers_tls = n_gpu_layers;
    // The layer-offload backends resolve their GPU layer count through
    // core_gpu_layers during the model load (#610).
    core_gpu_layers::Scope gpu_layers_scope(n_gpu_layers);

    crispasr_session* s = nullptr;
    if (backend_name && backend_name[0] != '\0') {
        s = crispasr_session_open_explicit(model_path, backend_name, n_threads);
    } else {
        s = crispasr_session_open(model_path, n_threads);
    }

    g_open_use_gpu_tls = prev_use_gpu;
    g_open_verbosity_tls = prev_verbosity;
    g_open_flash_attn_tls = prev_flash_attn;
    g_open_n_gpu_layers_tls = prev_n_gpu_layers;
    return s;
}

CA_EXPORT const char* crispasr_session_backend(crispasr_session* s) {
    return s ? s->backend.c_str() : "";
}

// Acoustic language detected by the last transcribe, written into `out_buf` as
// an ISO-639-1 code (e.g. "en"). Only whisper decodes an in-session acoustic
// language; other backends (and whisper before its first pass) fall back to
// the session's source-language hint, then "unknown". Returns the code length
// (bytes, not counting NUL) or -1 on bad args. This is distinct from the
// backend-agnostic text-LID pass (crispasr_text_detect_language), which runs
// CLD3 + fastText over the transcript.
CA_EXPORT int crispasr_session_detected_language(crispasr_session* s, char* out_buf, int out_cap) {
    if (!s || !out_buf || out_cap <= 0)
        return -1;
    std::string lang;
    if (!s->detected_lang.empty())
        lang = s->detected_lang;
    else if (!s->source_language.empty())
        lang = s->source_language;
    else
        lang = "unknown";
    std::strncpy(out_buf, lang.c_str(), out_cap - 1);
    out_buf[out_cap - 1] = '\0';
    return (int)lang.size();
}

// Return the sample rate the backend expects for input PCM. Callers should
// use this with crispasr_audio_load_at_rate() to decode audio directly at
// the model's native rate, avoiding a lossy down-then-up resample.
CA_EXPORT int crispasr_session_input_sample_rate(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_MELOTTS
    // uses OpenVoice2
    if (s->backend.find("melo") == 0 && s->melotts_ctx)
        return 22050;
#endif
        // Backends that operate at 24 kHz internally.
#ifdef CA_HAVE_BT2_TTS
    if (s->backend.find("bt2-tts") == 0 && s->bt2_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_POCKET
    if (s->backend.find("pocket-tts") == 0 && s->pocket_tts_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_POKKA
    if (s->pokka_tts_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->backend.find("vibevoice") == 0 && s->vibevoice_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->backend.find("qwen3-tts") == 0 && s->qwen3_tts_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_OMNIVOICE
    if (s->backend.find("omnivoice") == 0 && s->omnivoice_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_F5TTS
    // match set_voice logic
    if (s->f5tts_ctx) {
        int from_model = f5_tts_sample_rate(s->f5tts_ctx);
        return from_model > 0 ? from_model : 24000;
    }
#endif
#ifdef CA_HAVE_INDEXTTS
    if (s->backend.find("indextts") == 0 && s->indextts_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_TADA
    if (s->backend.find("tada") == 0 && s->tada_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_CHATTERBOX
    // Both 24 kHz and 16 kHz are used in generating a voice reference, so using the higher of the two.
    if (s->backend.find("chatterbox") == 0 && s->chatterbox_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_KYUTAI_STT
    if (s->kyutai_ctx)
        return 24000;
#endif
        // Backends with model-level sample_rate hparams.
#ifdef CA_HAVE_MOSS_TTS
    // Same for input and output (24 kHz)
    if (s->moss_tts_ctx)
        return moss_tts_sampling_rate(s->moss_tts_ctx);
#endif
#ifdef CA_HAVE_MOSS_TTS_LOCAL
    // Same for input and output (48 kHz)
    if (s->moss_tts_local_ctx)
        return moss_tts_local_sampling_rate(s->moss_tts_local_ctx);
#endif
#ifdef CA_HAVE_IRODORI_TTS
    // Same for input and output (48 kHz)
    if (s->irodori_ctx)
        return irodori_tts_sample_rate(s->irodori_ctx);
#endif
#ifdef CA_HAVE_PARAKEET
    if (s->parakeet_ctx)
        return parakeet_sample_rate(s->parakeet_ctx);
#endif
#ifdef CA_HAVE_CANARY
    if (s->canary_ctx)
        return canary_sample_rate(s->canary_ctx);
#endif
#ifdef CA_HAVE_CANARY_QWEN
    if (s->canary_qwen_ctx)
        return canary_qwen_sample_rate(s->canary_qwen_ctx);
#endif
#ifdef CA_HAVE_LFM2_AUDIO
    if (s->lfm2_audio_ctx)
        return lfm2_audio_sample_rate(s->lfm2_audio_ctx);
#endif
#ifdef CA_HAVE_LFM3_AUDIO
    if (s->lfm3_audio_ctx)
        return lfm3_audio_sample_rate(s->lfm3_audio_ctx);
#endif
#ifdef CA_HAVE_NEMOTRON
    if (s->nemotron_ctx)
        return nemotron_sample_rate(s->nemotron_ctx);
#endif
#ifdef CA_HAVE_GIGAAM
    if (s->gigaam_ctx)
        return gigaam_sample_rate(s->gigaam_ctx);
#endif
#ifdef CA_HAVE_CTC
    if (s->ctc_ctx)
        return canary_ctc_sample_rate(s->ctc_ctx);
#endif
    // Default: Whisper-family and all other backends expect 16 kHz.
    return CRISPASR_SAMPLE_RATE;
}

CA_EXPORT int crispasr_session_set_pcm_sample_rate(crispasr_session* s, int rate) {
    if (!s || rate <= 0)
        return -1;
    s->pcm_sample_rate = rate;
    return 0;
}

// #332: the sample rate of the PCM produced by crispasr_session_synthesize /
// _synthesize_raw / _synthesize_streaming / _get_disclaimer_pcm /
// _speech_to_speech for this session's backend. Before this getter callers
// had to hard-code "backend-native sample rate" per backend.
//
// This is the session-ABI mirror of the CLI adapters' tts_sample_rate()
// (examples/cli/crispasr_backend.h — default 24 kHz, overridden per backend).
// Keep the two in sync: a new TTS backend whose adapter overrides
// tts_sample_rate() needs the same rate here, and one that keeps the 24 kHz
// default needs nothing (the fallthrough below covers every audio-producing
// ctx). Returns 0 for a NULL session or a backend with no audio output
// (ASR-only) — "0 = no audio", mirroring input_sample_rate's NULL contract.
//
// Note melotts: the CLI adapter reports 22050 after an OpenVoice2 clone pass
// converts its output; the session ABI has no OV2 path, so the model hparam
// is always the right answer here.
CA_EXPORT int crispasr_session_output_sample_rate(crispasr_session* s) {
    if (!s)
        return 0;
        // Rate is a model hparam — ask the context (CLI-adapter fallbacks kept).
#if defined(CA_HAVE_MELOTTS) && defined(CA_HAVE_OPEN_VOICE2)
    if (s->melotts_ctx && s->ov2_ctx && !s->ov2_ref_pcm.empty())
        return openvoice2_sample_rate(s->ov2_ctx);
#endif
#ifdef CA_HAVE_BANANAMIND_TTS
    if (s->bananamind_tts_ctx)
        return bananamind_tts_sample_rate(s->bananamind_tts_ctx);
#endif
#ifdef CA_HAVE_F5TTS
    if (s->f5tts_ctx)
        return f5_tts_sample_rate(s->f5tts_ctx);
#endif
#ifdef CA_HAVE_FASTPITCH
    if (s->fastpitch_ctx)
        return fastpitch_tts_sample_rate(s->fastpitch_ctx);
#endif
#ifdef CRISPASR_HAVE_MMS_GRC
    if (s->mms_grc_ctx)
        return MMS_GRC_SAMPLE_RATE;
#endif
#ifdef CA_HAVE_TINY_VOCA
    if (s->tiny_voca_ctx)
        return tiny_voca_sample_rate(s->tiny_voca_ctx);
#endif
#ifdef CA_HAVE_IRODORI_TTS
    if (s->irodori_ctx)
        return irodori_tts_sample_rate(s->irodori_ctx);
#endif
#ifdef CA_HAVE_SUPERTONIC
    if (s->supertonic_ctx)
        return supertonic_sample_rate(s->supertonic_ctx);
#endif
#ifdef CA_HAVE_MELOTTS
    // NOTE: It's 22050 natively if voice cloning is on, but since making this
    // value dynamic would complicate API usage, we will upsample to 44100
    // when voice cloning is enabled to get a consistent output sample rate.
    if (s->melotts_ctx)
        return melotts_sample_rate(s->melotts_ctx);
#endif
#ifdef CA_HAVE_MOSS_TTS
    if (s->moss_tts_ctx)
        return moss_tts_sampling_rate(s->moss_tts_ctx);
#endif
#ifdef CA_HAVE_MOSS_TTS_LOCAL
    if (s->moss_tts_local_ctx)
        return moss_tts_local_sampling_rate(s->moss_tts_local_ctx);
#endif
#ifdef CA_HAVE_PIPER
    if (s->piper_ctx)
        return piper_tts_sample_rate(s->piper_ctx);
#endif
        // Fixed non-24 kHz rates (same constants as the CLI adapters).
#ifdef CA_HAVE_DIA
    if (s->dia_tts_ctx)
        return 44100;
#endif
#ifdef CA_HAVE_PARLER_TTS
    if (s->parler_tts_ctx)
        return 44100;
#endif
#ifdef CA_HAVE_ZONOS
    if (s->zonos_ctx)
        return 44100;
#endif
#ifdef CA_HAVE_DOTS_TTS
    if (s->dots_tts_ctx)
        return 48000;
#endif
#ifdef CA_HAVE_FIREREDTTS3
    if (s->fireredtts3_ctx)
        return fireredtts3_tts_sample_rate(s->fireredtts3_ctx);
#endif
#ifdef CA_HAVE_SIDON
    if (s->sidon_ctx)
        return 48000;
#endif
#ifdef CA_HAVE_VOXCPM2
    if (s->voxcpm2_ctx)
        return 48000;
#endif
#ifdef CA_HAVE_VOXCPM2_VAE
    if (s->voxcpm2_vae_ctx)
        return 48000;
#endif
#ifdef CA_HAVE_SPEECHT5
    if (s->speecht5_ctx)
        return 16000;
#endif
#ifdef CA_HAVE_MEANVC2
    if (s->meanvc2_ctx)
        return 16000;
#endif
        // Every remaining audio-producing ctx uses the 24 kHz adapter default.
#ifdef CA_HAVE_BT2_TTS
    // Breeze-TTS-2 renders through the qwen3-tts-tokenizer-12hz codec (24 kHz),
    // as its CLI adapter's tts_sample_rate() says. It had no arm here and
    // reported 0 Hz (tests/test-session-output-rate-parity.cpp).
    if (s->bt2_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_BARK
    if (s->bark_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_COSYVOICE3
    if (s->cosyvoice3_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_CSM
    if (s->csm_tts_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_INDEXTTS
    if (s->indextts_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_KOKORO
    if (s->kokoro_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_KUGELAUDIO
    if (s->kugelaudio_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_LFM2_AUDIO
    if (s->lfm2_audio_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_LFM3_AUDIO
    if (s->lfm3_audio_ctx)
        return 24000; // LiquidCodec speech output; ASR input stays 16 kHz
#endif
#ifdef CA_HAVE_MINI_OMNI2
    if (s->mini_omni2_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_MIOTTS
    if (s->miotts_ctx)
        return miotts_get_sample_rate(s->miotts_ctx);
#endif
#ifdef CA_HAVE_ZONOS3
    if (s->zonos3_ctx)
        return zonos3_tts_get_sample_rate(s->zonos3_ctx);
#endif
#ifdef CA_HAVE_ARKTTS
    if (s->arktts_ctx)
        return arktts_get_sample_rate(s->arktts_ctx);
#endif
#ifdef CA_HAVE_CONFUCIUS4_TTS
    if (s->confucius4_ctx)
        return 22050;
#endif
#ifdef CA_HAVE_OMNIVOICE
    if (s->omnivoice_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_ORPHEUS
    if (s->orpheus_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_OUTETTS
    if (s->outetts_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_POCKET
    if (s->pocket_tts_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_POKKA
    if (s->pokka_tts_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_ctx)
        return 24000;
#endif
#ifdef CA_HAVE_VOXTRAL_TTS
    if (s->voxtral_tts_ctx)
        return 24000;
#endif
    return 0; // ASR-only backend: no audio output
}

// #332: channel counts for the session's audio input and output. Everything
// the session ABI transcribes, synthesizes or s2s-transforms today is MONO;
// source separation is the stereo exception and has its own surface
// (crispasr_session_separate + separate_sample_rate). Exposed as getters
// rather than documented constants so a future multi-channel backend is an
// additive change for callers, not a silent contract break.
// Return 0 on a NULL session; output_channels is 0 when the backend
// produces no audio output (same contract as output_sample_rate).
CA_EXPORT int crispasr_session_input_channels(crispasr_session* s) {
    if (!s)
        return 0;
    return 1;
}

CA_EXPORT int crispasr_session_output_channels(crispasr_session* s) {
    if (!s)
        return 0;
    return crispasr_session_output_sample_rate(s) > 0 ? 1 : 0;
}

// CTC vocabulary access. Surfaces the vocabulary pieces
// already loaded from the GGUF so callers can detokenize a greedy CTC decode
// over crispasr_session_result_logits. Returns 0 / "" for other backends.
CA_EXPORT int crispasr_session_n_vocab(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_OMNIASR
    if ((s->backend.rfind("omniasr", 0) == 0) && s->omniasr_ctx)
        return omniasr_n_vocab((omniasr_context*)s->omniasr_ctx);
#endif
#ifdef CA_HAVE_WAV2VEC2
    if ((s->backend == "wav2vec2" || s->backend == "hubert" || s->backend == "data2vec") && s->wav2vec2_ctx)
        return (int)s->wav2vec2_ctx->vocab.size();
#endif
#ifdef CA_HAVE_CTC
    if ((s->backend == "canary-ctc" || s->backend == "fastconformer-ctc") && s->ctc_ctx)
        return canary_ctc_n_vocab(s->ctc_ctx);
#endif
#ifdef CA_HAVE_FIRERED
    if (s->firered_ctx)
        return firered_asr_n_ctc_vocab((firered_asr_context*)s->firered_ctx);
#endif
    return 0;
}

CA_EXPORT const char* crispasr_session_token_text(crispasr_session* s, int id) {
    if (!s || id < 0)
        return "";
#ifdef CA_HAVE_OMNIASR
    if ((s->backend.rfind("omniasr", 0) == 0) && s->omniasr_ctx)
        return omniasr_token_text((omniasr_context*)s->omniasr_ctx, id);
#endif
#ifdef CA_HAVE_WAV2VEC2
    if ((s->backend == "wav2vec2" || s->backend == "hubert" || s->backend == "data2vec") && s->wav2vec2_ctx) {
        const auto& v = s->wav2vec2_ctx->vocab;
        return (id < (int)v.size()) ? v[id].c_str() : "";
    }
#endif
#ifdef CA_HAVE_CTC
    if ((s->backend == "canary-ctc" || s->backend == "fastconformer-ctc") && s->ctc_ctx)
        return canary_ctc_token_text(s->ctc_ctx, id);
#endif
#ifdef CA_HAVE_FIRERED
    auto* firered = (firered_asr_context*)s->firered_ctx;
    if (id >= 0 && id < firered_asr_n_ctc_vocab(firered)) {
        const char* piece = firered_asr_token_text(firered, id);
        return piece ? piece : "";
    }
#endif
    return "";
}

/// Comma-separated list of backend names compiled into this libwhisper.
/// e.g. "whisper,parakeet". Slim builds expose fewer. Used by language
/// bindings to show the user which formats are runtime-ready.
CA_EXPORT int crispasr_session_available_backends(char* out_csv, int out_cap) {
    if (!out_csv || out_cap <= 0)
        return -1;
    std::string list = "whisper";
    if (const char* path = crispasr_env::get("CRISPASR_TINYASR_LIBRARY"); path && *path)
        list += ",tinyasr";
#ifdef CA_HAVE_PARAKEET
    list += ",parakeet,reazonspeech,phonon2";
#endif
#ifdef CA_HAVE_NEMOTRON
    list += ",nemotron";
#endif
#ifdef CA_HAVE_GIGAAM
    list += ",gigaam";
#endif
#ifdef CA_HAVE_XASR
    list += ",xasr";
#endif
#ifdef CA_HAVE_DOLPHIN
    list += ",dolphin";
#endif
#ifdef CA_HAVE_CANARY
    list += ",canary";
#endif
#ifdef CA_HAVE_CANARY_QWEN
    list += ",canary-qwen";
#endif
#ifdef CA_HAVE_INDEX_ECHO
    list += ",index-echo";
#endif
#ifdef CA_HAVE_LFM2_AUDIO
    list += ",lfm2-audio";
#endif
#ifdef CA_HAVE_LFM3_AUDIO
    list += ",lfm3-audio";
#endif
#ifdef CA_HAVE_MINI_OMNI2
    list += ",mini-omni2";
#endif
#ifdef CA_HAVE_SIDON
    list += ",sidon";
#endif
#ifdef CA_HAVE_QWEN3
    list += ",qwen3";
    list += ",raon-speech"; // #455: a qwen3asr GGUF with qwen3asr.variant = raon-speech
#endif
#ifdef CA_HAVE_HIGGS_STT
    list += ",higgs-stt";
#endif
#ifdef CA_HAVE_COHERE
    list += ",cohere";
#endif
#ifdef CA_HAVE_COHERE_V2
    list += ",cohere_v2";
#endif
#ifdef CA_HAVE_GRANITE
    list += ",granite,granite-4.1,granite-4.1-plus,granite-4.1-nar";
#endif
#ifdef CA_HAVE_CTC
    list += ",fastconformer-ctc,canary-ctc";
#endif
#ifdef CA_HAVE_VOXTRAL
    list += ",voxtral";
#endif
#ifdef CA_HAVE_VOXTRAL4B
    list += ",voxtral4b";
#endif
#ifdef CA_HAVE_VOXTRAL_TTS
    list += ",voxtral-tts";
#endif
#ifdef CA_HAVE_WAV2VEC2
    list += ",wav2vec2";
#endif
#ifdef CA_HAVE_VIBEVOICE
    list += ",vibevoice,vibevoice-streaming,vibevoice-tts,vibevoice-1.5b";
#endif
#ifdef CA_HAVE_KUGELAUDIO
    list += ",kugelaudio";
#endif
#ifdef CA_HAVE_ZONOS
    list += ",zonos";
#endif
#ifdef CA_HAVE_QWEN3_TTS
    list += ",qwen3-tts";
#endif
#ifdef CA_HAVE_MIOTTS
    list += ",miotts";
#endif
#ifdef CA_HAVE_ZONOS3
    list += ",zonos3";
#endif
#ifdef CA_HAVE_ARKTTS
    list += ",arktts";
#endif
#ifdef CA_HAVE_CONFUCIUS4_TTS
    list += ",confucius4-tts";
#endif
#ifdef CA_HAVE_BT2_TTS
    list += ",bt2-tts";
#endif
#ifdef CA_HAVE_PIANO_TRANSCRIPTION
    list += ",piano-transcription";
#endif
#ifdef CA_HAVE_BASIC_PITCH
    list += ",basic-pitch";
#endif
#ifdef CA_HAVE_ONSETS_AND_FRAMES
    list += ",onsets-and-frames";
#endif
#ifdef CA_HAVE_HFT_TRANSFORMER
    list += ",hft-transformer";
#endif
#ifdef CA_HAVE_MT3
    list += ",mt3";
#endif
#ifdef CA_HAVE_MOSS_TTS
    list += ",moss-tts";
#endif
#ifdef CA_HAVE_MOSS_TTS_LOCAL
    list += ",moss-tts-local";
#endif
#ifdef CA_HAVE_OMNIVOICE
    list += ",omnivoice";
#endif
#ifdef CA_HAVE_GLMASR
    list += ",glm-asr";
#endif
#ifdef CA_HAVE_HTDEMUCS
    list += ",htdemucs";
#endif
#ifdef CA_HAVE_MEL_BAND_ROFORMER
    list += ",mel-band-roformer";
#endif
#ifdef CA_HAVE_SCNET
    list += ",scnet";
#endif
#ifdef CA_HAVE_MINI_BS_ROFORMER
    list += ",mini-bs-roformer";
#endif
#ifdef CA_HAVE_VOICE_ISOLATOR
    list += ",voice-isolator";
#endif
#ifdef CA_HAVE_MT_SIDON
    list += ",mtsidon";
#endif
#ifdef CA_HAVE_CREPE
    list += ",crepe";
#endif
#ifdef CA_HAVE_BEAT_THIS
    list += ",beat-this";
#endif
#ifdef CA_HAVE_BTC_CHORDS
    list += ",btc-chords";
#endif
#ifdef CA_HAVE_TABCNN
    list += ",tabcnn";
#endif
#ifdef CA_HAVE_RVC_SVC
    list += ",rvc-svc";
#endif
#ifdef CA_HAVE_MEANVC2
    list += ",meanvc2";
#endif
#ifdef CA_HAVE_KYUTAI
    list += ",kyutai-stt";
#endif
#ifdef CA_HAVE_FIRERED
    list += ",firered-asr";
#endif
#ifdef CA_HAVE_MOONSHINE
    list += ",moonshine";
#endif
#ifdef CA_HAVE_HIKARI
    list += ",hikari";
#endif
#ifdef CA_HAVE_MOONSHINE_STREAMING
    list += ",moonshine-streaming";
#ifdef CRISPASR_HAS_ONNX
    list += ",moonshine-onnx";
#endif
#endif
#ifdef CA_HAVE_GEMMA4_E2B
    list += ",gemma4-e2b";
#endif
#ifdef CA_HAVE_OMNIASR
    // The session-open dispatcher uses a prefix match
    // (`backend.rfind("omniasr", 0) == 0`) so every omniasr-* variant
    // routes through the same handler. Advertise the variants
    // CrisperWeaver's catalogue uses so the front-door
    // available_backends check (which is strict string equality)
    // accepts them.
    list += ",omniasr,omniasr-300m,omniasr-llm,omniasr-llm-unlimited";
#endif
#ifdef CA_HAVE_ORPHEUS
    list += ",orpheus";
#endif
#ifdef CA_HAVE_KOKORO
    list += ",kokoro";
#endif
#ifdef CA_HAVE_CHATTERBOX
    list +=
        ",chatterbox,chatterbox-turbo,chatterbox-nano,chatterbox-finnish-nano,kartoffelbox-turbo,lahgtna-chatterbox";
#endif
#ifdef CA_HAVE_BANANAMIND_TTS
    list += ",bananamind-tts";
#endif
#ifdef CA_HAVE_TADA
    list += ",tada,tada-1b,tada-tts-1b,tada-3b-ml";
#endif
#ifdef CA_HAVE_OUTETTS
    list += ",outetts";
#endif
#ifdef CA_HAVE_CSM
    list += ",csm";
#endif
#ifdef CA_HAVE_DIA
    list += ",dia";
#endif
#ifdef CA_HAVE_DOTS_TTS
    list += ",dots-tts";
#endif
#ifdef CA_HAVE_FIREREDTTS3
    list += ",fireredtts3";
#endif
#ifdef CA_HAVE_POCKET
    list += ",pocket-tts,pocket-tts-de,pocket-tts-es,pocket-tts-it,pocket-tts-pt,pocket-tts-fr";
#endif
#ifdef CA_HAVE_POKKA
    list += ",pokka-tts";
#endif
#ifdef CA_HAVE_FASTPITCH
    list += ",fastpitch";
#endif
#ifdef CRISPASR_HAVE_MMS_GRC
    list += ",mms-grc";
#endif
#ifdef CA_HAVE_TINY_VOCA
    list += ",tiny-voca";
#endif
#ifdef CA_HAVE_SPEECHT5
    list += ",speecht5";
#endif
#ifdef CA_HAVE_BARK
    list += ",bark";
#endif
#ifdef CA_HAVE_PARLER_TTS
    list += ",parler-tts";
#endif
#ifdef CA_HAVE_VOXCPM2
    list += ",voxcpm2-tts";
#endif
#ifdef CA_HAVE_VOXCPM2_VAE
    list += ",voxcpm2-vae";
#endif
#ifdef CA_HAVE_COSYVOICE3
    list += ",cosyvoice3-tts,cosyvoice3-tts-rl";
#endif
#ifdef CA_HAVE_INDEXTTS
    list += ",indextts";
#endif
#ifdef CA_HAVE_F5TTS
    list += ",f5-tts";
#endif
#ifdef CA_HAVE_IRODORI_TTS
    list += ",irodori-tts";
#endif
#ifdef CA_HAVE_SUPERTONIC
    list += ",supertonic";
#endif
#ifdef CA_HAVE_PIPER
    list += ",piper";
#endif
#ifdef CA_HAVE_MELOTTS
    list += ",melotts";
#endif
#ifdef CA_HAVE_M2M100
    // m2m100-wmt21 routes through the same m2m100 engine (WMT21 Dense
    // support) — advertise it so CrisperWeaver's strict front-door check
    // accepts ModelDefinitions tagged backend='m2m100-wmt21'.
    list += ",m2m100,m2m100-wmt21,marian";
#endif
#ifdef CA_HAVE_T5_TRANSLATE
    list += ",madlad";
#endif
#ifdef CA_HAVE_MIMO_ASR
    list += ",mimo-asr";
#endif
#ifdef CA_HAVE_ARK_ASR
    list += ",ark-asr";
#endif
#ifdef CA_HAVE_MOSS_AUDIO
    list += ",moss-audio";
#endif
#ifdef CA_HAVE_HOJO_ASR
    list += ",hojo-asr";
#endif
#ifdef CA_HAVE_MOSS_TRANSCRIBE
    list += ",moss-transcribe";
#endif
#ifdef CA_HAVE_JAIS_ASR
    list += ",jais-asr";
#endif
#ifdef CA_HAVE_MOSS_DIARIZE
    list += ",moss-diarize";
#endif
#ifdef CA_HAVE_DOTS_SCRIBE
    list += ",dots-scribe";
#endif
#ifdef CA_HAVE_QWEN3
    // mega-asr is a Qwen3-ASR variant (LoRA merged offline) — dispatch
    // through the qwen3 path in session_open_explicit / transcribe.
    // Advertised separately so CrisperWeaver's strict front-door check
    // accepts ModelDefinitions tagged backend='mega-asr'.
    list += ",mega-asr";
#endif
#ifdef CA_HAVE_FUNASR
    list += ",funasr";
#endif
#ifdef CA_HAVE_PARAFORMER
    list += ",paraformer";
#endif
#ifdef CA_HAVE_SENSEVOICE
    list += ",sensevoice";
#endif
    std::strncpy(out_csv, list.c_str(), out_cap - 1);
    out_csv[out_cap - 1] = '\0';
    return (int)list.size();
}

// Shared greedy generation loop for Voxtral-family audio-LLM backends.
// Each backend provides its own function pointers via the VoxtralOps trait
// struct below so we can share the code without pulling in the full
// CLI's crispasr_llm_pipeline.h (which depends on whisper_params and
// other CLI-only machinery).
//
// Prompt convention matches the Tekken template the CLI uses:
//   "<s>[INST][BEGIN_AUDIO]" + audio-pad×N_enc + "[/INST]lang:<LANG>[TRANSCRIBE]"
// The audio-pad slot embeddings are replaced in place with the encoder
// output so the LLM attends to the real audio features.
template <typename Ctx> struct VoxtralFamilyOps {
    // Function-pointer plumbing — populated via factory methods below so
    // we can template over either voxtral_* or voxtral4b_* without
    // macro-pasting.
    typedef float* (*ComputeMelFn)(Ctx*, const float*, int, int*, int*);
    typedef float* (*RunEncoderFn)(Ctx*, const float*, int, int, int*, int*);
    typedef int32_t* (*TokenizeFn)(Ctx*, const char*, int*);
    typedef float* (*EmbedTokensFn)(Ctx*, const int32_t*, int);
    typedef bool (*KvInitFn)(Ctx*, int);
    typedef void (*KvResetFn)(Ctx*);
    typedef int (*KvTensorsFn)(Ctx*, ggml_tensor**, int);
    typedef float* (*RunLlmKvFn)(Ctx*, const float*, int, int, int*, int*);
    typedef const uint8_t* (*TokenTextFn)(Ctx*, int, int*);

    ComputeMelFn compute_mel = nullptr;
    RunEncoderFn run_encoder = nullptr;
    TokenizeFn tokenize = nullptr;
    EmbedTokensFn embed_tokens = nullptr;
    KvInitFn kv_init = nullptr;
    KvResetFn kv_reset = nullptr;
    KvTensorsFn kv_tensors = nullptr;
    RunLlmKvFn run_llm_kv = nullptr;
    TokenTextFn token_text = nullptr;

    int audio_pad_id = 24; // Tekken <audio_pad>
    int eos_id = 2;        // Tekken </s>
};

template <typename Ctx>
static crispasr_session_result* run_voxtral_family(Ctx* ctx, const VoxtralFamilyOps<Ctx>& ops, const float* pcm,
                                                   int n_samples, const std::string& language,
                                                   const std::string& ask = std::string(), int beam_size = 1,
                                                   float temperature = 0.0f, uint64_t seed = 0, int max_new = 512) {
    auto* r = new crispasr_session_result();
    r->segments.reserve(1);

    // 1.+2. Mel spectrogram and audio encoder, one 30 s window at a time (the
    // encoder takes 3000 mel frames). The windows' embeddings are concatenated
    // into one audio run that the LLM decodes in one context, as the CLI's
    // crispasr_run_voxtral_style_pipeline_streamed does. Up to 30 s (and for
    // an empty buffer) this is the single call it was before.
    constexpr int kWindowSamples = 30 * 16000;
    const int n_windows = std::max(1, (n_samples + kWindowSamples - 1) / kWindowSamples);
    std::vector<float> audio_embeds;
    int N_enc = 0, enc_dim = 0, n_per_window = 0;
    for (int w = 0; w < n_windows; w++) {
        const int start = w * kWindowSamples;
        const int len = std::min(kWindowSamples, n_samples - start);
        int n_mels = 0, T_mel = 0;
        float* mel = ops.compute_mel(ctx, pcm + start, len, &n_mels, &T_mel);
        if (!mel) {
            delete r;
            return nullptr;
        }
        int n_win = 0, dim = 0;
        float* emb = ops.run_encoder(ctx, mel, n_mels, T_mel, &n_win, &dim);
        std::free(mel);
        if (!emb || (w > 0 && (dim != enc_dim || n_win != n_per_window))) {
            std::free(emb);
            delete r;
            return nullptr;
        }
        if (w == 0) {
            n_per_window = n_win;
            audio_embeds.reserve((size_t)n_windows * (size_t)n_win * (size_t)dim);
        }
        enc_dim = dim;
        N_enc += n_win;
        audio_embeds.insert(audio_embeds.end(), emb, emb + (size_t)n_win * (size_t)dim);
        std::free(emb);
    }

    // 3. Tokenize prefix + build audio-pad run + tokenize suffix.
    //
    // Suffix branches on whether the user set a Q&A prompt via
    // `crispasr_session_set_ask`. With it: `[/INST]<question>` so the
    // audio-LLM answers free-form ("Summarize the speaker's tone",
    // "What did they say about Z"). Without it: the historical
    // `[/INST]lang:<X>[TRANSCRIBE]` template that asks for a verbatim
    // transcript in the target language. "auto" leaves the lang: marker
    // out, which is the model's own request for detecting the language
    // (mistral_common's TranscriptionRequest without a language).
    const char* prefix = "<s>[INST][BEGIN_AUDIO]";
    std::string suffix = "[/INST]";
    if (!ask.empty())
        suffix += ask;
    else if (language == "auto")
        suffix += "[TRANSCRIBE]";
    else
        suffix += "lang:" + (language.empty() ? std::string("en") : language) + "[TRANSCRIBE]";

    int n_pref = 0;
    int32_t* pref_ids = ops.tokenize(ctx, prefix, &n_pref);
    int n_suf = 0;
    int32_t* suf_ids = ops.tokenize(ctx, suffix.c_str(), &n_suf);
    if (!pref_ids || !suf_ids) {
        if (pref_ids)
            std::free(pref_ids);
        if (suf_ids)
            std::free(suf_ids);
        delete r;
        return nullptr;
    }

    // 4. Embed prefix.
    float* pref_embeds = ops.embed_tokens(ctx, pref_ids, n_pref);
    std::free(pref_ids);
    if (!pref_embeds) {
        std::free(suf_ids);
        delete r;
        return nullptr;
    }

    // 5. Embed suffix.
    float* suf_embeds = ops.embed_tokens(ctx, suf_ids, n_suf);
    std::free(suf_ids);
    if (!suf_embeds) {
        std::free(pref_embeds);
        delete r;
        return nullptr;
    }

    // 6. Splice [prefix][audio][suffix] into one embedding buffer, then
    //    prefill the KV cache with it in one shot.
    const int total_tokens = n_pref + N_enc + n_suf;
    std::vector<float> spliced((size_t)total_tokens * (size_t)enc_dim);
    std::memcpy(spliced.data(), pref_embeds, (size_t)n_pref * (size_t)enc_dim * sizeof(float));
    std::memcpy(spliced.data() + (size_t)n_pref * (size_t)enc_dim, audio_embeds.data(),
                (size_t)N_enc * (size_t)enc_dim * sizeof(float));
    std::memcpy(spliced.data() + (size_t)(n_pref + N_enc) * (size_t)enc_dim, suf_embeds,
                (size_t)n_suf * (size_t)enc_dim * sizeof(float));
    std::free(pref_embeds);
    std::free(suf_embeds);

    // 7. KV-cache prefill, with room for the decode budget `max_new`. Voxtral's
    // LLM has a 32k-token context; refuse rather than run past it (about
    // 25 min of audio in one call, reachable only with auto-chunking off).
    constexpr int kVoxtralContext = 32768;
    if (total_tokens + max_new + 16 > kVoxtralContext) {
        fprintf(stderr,
                "crispasr: voxtral: %d prompt + %d decode tokens exceed the %d-token context; enable auto-chunking\n",
                total_tokens, max_new, kVoxtralContext);
        delete r;
        return nullptr;
    }
    if (!ops.kv_init(ctx, total_tokens + max_new + 16)) {
        delete r;
        return nullptr;
    }
    ops.kv_reset(ctx);

    int out_n_tok = 0, out_vocab = 0;
    float* logits = ops.run_llm_kv(ctx, spliced.data(), total_tokens, 0, &out_n_tok, &out_vocab);
    if (!logits || out_vocab <= 0) {
        delete r;
        return nullptr;
    }

    // 8. Decode: beam search (PLAN §90) or greedy, then detokenize.
    // U+2581 (Tekken word-leading marker) → ASCII space, shared by both paths.
    auto decode_piece = [&](int id, float p, std::string& out_text, std::vector<ca_token_record>& out_toks) {
        int tok_len = 0;
        const uint8_t* tok_bytes = ops.token_text(ctx, id, &tok_len);
        std::string piece;
        if (tok_bytes && tok_len > 0)
            piece.assign(reinterpret_cast<const char*>(tok_bytes), (size_t)tok_len);
        std::string decoded;
        decoded.reserve(piece.size());
        for (size_t ci = 0; ci < piece.size(); ci++) {
            if ((unsigned char)piece[ci] == 0xE2 && ci + 2 < piece.size() && (unsigned char)piece[ci + 1] == 0x96 &&
                (unsigned char)piece[ci + 2] == 0x81) {
                decoded += ' ';
                ci += 2;
            } else {
                decoded += piece[ci];
            }
        }
        out_text += decoded;
        ca_token_record tk;
        tk.text = std::move(decoded);
        tk.t0 = -1;
        tk.t1 = -1;
        tk.p = p;
        out_toks.push_back(std::move(tk));
    };

    std::string generated;
    generated.reserve(512);
    std::vector<ca_token_record> toks;
    toks.reserve(64);

    if (beam_size > 1) {
        // PLAN §90: session beam_size → voxtral beam decode.
        const float* prefill_last = logits + (size_t)(out_n_tok - 1) * (size_t)out_vocab;
        auto replay = [&](Ctx* c, const int32_t* tok_ids, int n, int pl) -> float* {
            float* emb = ops.embed_tokens(c, tok_ids, n);
            if (!emb)
                return nullptr;
            float* lg = ops.run_llm_kv(c, emb, n, pl, nullptr, nullptr);
            std::free(emb);
            return lg;
        };
        core_beam_decode::Config bcfg;
        bcfg.max_new_tokens = max_new;
        bcfg.eos_id = ops.eos_id;
        bcfg.vocab_size = out_vocab;
        bcfg.beam_size = beam_size;
        bcfg.prompt_len = total_tokens;
        core_kv_slots::keep_words(bcfg, ctx, ops.kv_tensors);
        auto br = core_beam_decode::run_with_probs(ctx, prefill_last, replay, bcfg);
        ops.kv_reset(ctx);
        std::free(logits);
        for (size_t i = 0; i < br.tokens.size(); i++) {
            if (br.tokens[i] == ops.eos_id)
                break;
            decode_piece(br.tokens[i], i < br.probs.size() ? br.probs[i] : -1.0f, generated, toks);
        }
    } else {
        int n_past = total_tokens;
        // temperature > 0 switches this loop from argmax to sampling. Seeded
        // once outside the loop so a fixed seed reproduces the whole sequence;
        // re-seeding per step would make every step draw from the same state.
        std::mt19937_64 rng(seed != 0 ? seed : (uint64_t)std::random_device{}());
        // The loop guard bans the token that would continue a repetition loop
        // and stops the decode once that fails (core/loop_guard.h); a decode
        // without a loop is byte-identical. CRISPASR_LOOP_GUARD_OFF=1 turns it off.
        const bool guard_on = !crispasr_env::truthy("CRISPASR_LOOP_GUARD_OFF");
        core_loop_guard::Guard guard;
        int step = 0;
        for (; step < max_new; ++step) {
            float* last = logits + (size_t)(out_n_tok - 1) * (size_t)out_vocab;
            if (guard.ban >= 0)
                last[guard.ban] = -INFINITY;
            int best = core_greedy_decode::argmax(last, out_vocab);
            if (temperature > 0.0f)
                best = core_greedy_decode::sample_temp(last, out_vocab, temperature, rng);
            // Probability of the token actually PICKED, not of the argmax —
            // they differ once sampling is on, and reporting the argmax's
            // confidence for a sampled token would silently overstate it.
            const float picked_p = core_greedy_decode::softmax_of(last, out_vocab, best, last[best]);
            std::free(logits);
            logits = nullptr;

            if (guard_on && !guard.accept(best, ops.eos_id)) {
                r->looped = true;
                break;
            }
            if (best == ops.eos_id)
                break;
            decode_piece(best, picked_p, generated, toks);

            int32_t next_id = best;
            float* next_emb = ops.embed_tokens(ctx, &next_id, 1);
            if (!next_emb)
                break;
            logits = ops.run_llm_kv(ctx, next_emb, 1, n_past, &out_n_tok, &out_vocab);
            std::free(next_emb);
            if (!logits)
                break;
            n_past += 1;
        }
        if (logits)
            std::free(logits);
        // A loop the guard broke that still ran to the cap has not been
        // repaired either.
        if (step == max_new && guard.kicks > 0)
            r->looped = true;
        if (r->looped)
            fprintf(stderr, "crispasr: voxtral: repetition loop in %.1f s of audio, stopped after %zu tokens\n",
                    n_samples / 16000.0, toks.size());
    }

    // One context over minutes of audio can fall into an n-gram loop; collapse
    // it as the granite adapter and the auto-chunk merge do (#218).
    crispasr_session_seg seg;
    seg.text = core_ngram::fix_loops(generated);
    seg.t0 = 0;
    seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
    seg.words = emit_words_from_tokens(toks);
    seg.tokens = std::move(toks);
    filter_words_by_ngram_collapse(seg.words);
    filter_tokens_by_ngram_collapse(seg.tokens);
    r->segments.push_back(std::move(seg));
    return r;
}

// ---------------------------------------------------------------------------
// Language-aware session transcribe. `language` is an ISO 639-1 code
// ("en", "de", "ja", ...). Passing NULL or empty keeps each backend's
// historical default (usually "en") so this is a strict superset of
// `crispasr_session_transcribe`. The instruction-tuned audio-LLM backends
// (qwen3, granite, glm-asr, moss-audio, mimo-asr) inject a "transcribe in
// <language>" prompt when a language is set; parakeet/wav2vec2 auto-detect
// or are mono-lingual and ignore the hint silently.
// ---------------------------------------------------------------------------

// Map an ISO-639-1 code to a plain English language name for prompt
// injection in the audio-LLM session dispatch. Thin alias over the shared
// core_lang::iso_to_english() (src/core/lang_names.h); kept as a named
// helper so the session dispatch call sites are unchanged.
static std::string ca_iso_to_english_lang(const std::string& code) {
    return core_lang::iso_to_english(code);
}

// Internal single-pass transcribe (used by best-of-N wrapper below).
static crispasr_session_result* transcribe_single(crispasr_session* s, const float* pcm, int n_samples,
                                                  const char* language);
static void session_apply_max_new_tokens(crispasr_session* s, int n);

// Moves a segment's times, and those of its words and tokens, by off_cs.
static void shift_segment(crispasr_session_seg& seg, int64_t off_cs) {
    seg.t0 += off_cs;
    seg.t1 += off_cs;
    for (auto& w : seg.words) {
        if (w.t0 >= 0)
            w.t0 += off_cs;
        if (w.t1 >= 0)
            w.t1 += off_cs;
    }
    for (auto& t : seg.tokens) {
        if (t.t0 >= 0)
            t.t0 += off_cs;
        if (t.t1 >= 0)
            t.t1 += off_cs;
    }
}

// transcribe_single, but with `split` a piece whose decode stopped in a
// repetition loop (result->looped) is decoded again in two halves, cut at the
// quietest 100 ms of its middle third, and a half of 20 s or more that loops
// again is halved in turn. A loop is a long-context effect: the 346 s window
// that loops in one voxtral context decodes cleanly in 120 s pieces. Should
// the halves fail, the looped text is kept rather than nothing. A looped
// result's token callbacks are held back by transcribe_single and fired here,
// once, for the text that is kept.
static crispasr_session_result* transcribe_piece(crispasr_session* s, const float* pcm, int n_samples,
                                                 const char* language, bool split) {
    constexpr int SR = 16000, kMinSplit = 20 * SR;
    crispasr_session_result* r = transcribe_single(s, pcm, n_samples, language);
    if (!r || !r->looped)
        return r;
    if (split && n_samples >= kMinSplit) {
        const size_t cut =
            audio_chunking::find_energy_min_split(pcm, (size_t)n_samples / 3, 2 * (size_t)n_samples / 3, SR / 10);
        fprintf(stderr, "crispasr: decoding %.1f s again as %.1f + %.1f s\n", n_samples / (double)SR, cut / (double)SR,
                (n_samples - cut) / (double)SR);
        const auto token_cb = s->token_cb;
        s->token_cb = nullptr; // the halves' words go out below, with the merged result
        crispasr_session_result* head = transcribe_piece(s, pcm, (int)cut, language, true);
        crispasr_session_result* tail = transcribe_piece(s, pcm + cut, n_samples - (int)cut, language, true);
        s->token_cb = token_cb;
        if (head && tail) {
            for (auto& seg : tail->segments) {
                shift_segment(seg, (int64_t)((double)cut / SR * 100.0));
                head->segments.push_back(std::move(seg));
            }
            head->looped = head->looped || tail->looped;
            std::swap(r, head);
        }
        delete head;
        delete tail;
    }
    _fire_word_callbacks(s, r);
    return r;
}

// Long-audio auto-chunking for the session API (fix/session-long-audio).
//
// The raw session transcribe is otherwise a single pass over the whole buffer;
// for short-segment models (moonshine, whisper, …) that degrades and slows
// badly past ~30 s, while the CLI/server dispatcher chunks long audio. This
// wraps transcribe_single so the session behaves like the CLI: slice long audio
// at energy minima (quiet cuts → no boundary dedup needed, PLAN #80b) and
// transcribe each piece, shifting timestamps back to the absolute timeline.
//
// Skipped for: backends that already chunk internally (parakeet/reazonspeech
// self-chunk in transcribe_single); an explicit chunked request
// (parakeet_force_chunk_seconds >= 0); return_logits sessions (per-slice CTC
// grids can't be merged meaningfully); and audio at/under the window. Gate:
// CRISPASR_SESSION_AUTOCHUNK=0 disables (default on — it fixes a degradation and
// matches the CLI); CRISPASR_SESSION_CHUNK_SECONDS overrides the window. The
// default window is 30 s for every backend but voxtral (see session_default_chunk_seconds);
// CRISPASR_SESSION_PERBACKEND_CHUNK=1 opts into per-backend windows (F4:
// moonshine 20 s) — kept gated because it needs more A/B (regressed the one
// long clip measured; see session_default_chunk_seconds).
static crispasr_session_result* transcribe_autochunk(crispasr_session* s, const float* pcm, int n_samples,
                                                     const char* language) {
    const int SR = 16000;
    bool enabled = true;
    if (s->autochunk_enabled >= 0) {
        enabled = (s->autochunk_enabled != 0);
    } else if (const char* e = getenv("CRISPASR_SESSION_AUTOCHUNK")) {
        enabled = atoi(e) != 0;
    }
    bool perbackend = false;
    if (const char* e = getenv("CRISPASR_SESSION_PERBACKEND_CHUNK"))
        perbackend = atoi(e) != 0;
    int chunk_s = core_session::session_default_chunk_seconds(s->backend, perbackend);
    if (s->autochunk_seconds > 0) {
        chunk_s = s->autochunk_seconds;
    } else if (const char* e = getenv("CRISPASR_SESSION_CHUNK_SECONDS")) {
        chunk_s = std::max(5, atoi(e));
    }

    const bool already_chunking = (s->parakeet_force_chunk_seconds >= 0);
    if (!core_session::session_autochunk_applicable(enabled, s->backend, n_samples, SR, chunk_s, s->return_logits,
                                                    already_chunking)) {
        if (s->max_new_tokens_per_second > 0.0f) {
            const int saved_tokens = s->max_new_tokens;
            session_apply_max_new_tokens(s, core_session::compute_piece_max_tokens(s->max_new_tokens_per_second,
                                                                                   s->max_new_tokens_min, n_samples, SR,
                                                                                   saved_tokens));
            crispasr_session_result* r = transcribe_piece(s, pcm, n_samples, language, enabled);
            session_apply_max_new_tokens(s, saved_tokens);
            return r;
        }
        return transcribe_piece(s, pcm, n_samples, language, enabled);
    }

    auto ranges =
        audio_chunking::split_at_energy_minima(pcm, (size_t)n_samples, (size_t)chunk_s * SR, (size_t)(5 * SR));
    // Issue #471: never transcribe a speech-free remainder on its own (LLM
    // backends hallucinate on it). No-op for a single range.
    if (audio_chunking::speechless_gate_enabled())
        ranges = audio_chunking::drop_speechless_ranges(pcm, (size_t)n_samples, ranges, (size_t)(SR / 10));
    if (ranges.size() == 1 && ranges[0].first == 0 && (int)ranges[0].second == n_samples) {
        if (s->max_new_tokens_per_second > 0.0f) {
            const int saved_tokens = s->max_new_tokens;
            session_apply_max_new_tokens(s, core_session::compute_piece_max_tokens(s->max_new_tokens_per_second,
                                                                                   s->max_new_tokens_min, n_samples, SR,
                                                                                   saved_tokens));
            crispasr_session_result* r = transcribe_piece(s, pcm, n_samples, language, true);
            session_apply_max_new_tokens(s, saved_tokens);
            return r;
        }
        return transcribe_piece(s, pcm, n_samples, language, true);
    }
    if (ranges.empty()) // every slice was digital silence: nothing to transcribe
        return new crispasr_session_result();

    auto* merged = new crispasr_session_result();
    for (const auto& range : ranges) {
        const size_t b = range.first, e = range.second;
        const int saved_tokens = s->max_new_tokens;
        if (s->max_new_tokens_per_second > 0.0f) {
            session_apply_max_new_tokens(s, core_session::compute_piece_max_tokens(s->max_new_tokens_per_second,
                                                                                   s->max_new_tokens_min, (int)(e - b),
                                                                                   SR, saved_tokens));
        }
        crispasr_session_result* part = transcribe_piece(s, pcm + b, (int)(e - b), language, true);
        if (s->max_new_tokens_per_second > 0.0f) {
            session_apply_max_new_tokens(s, saved_tokens);
        }
        if (!part)
            continue;
        if (merged->backend.empty())
            merged->backend = part->backend;
        const int64_t off_cs = (int64_t)((double)b / SR * 100.0);
        for (auto& seg : part->segments) {
            shift_segment(seg, off_cs);
            filter_tokens_by_ngram_collapse(seg.tokens);
            // Chunked long audio can send a short-segment model (moonshine) into
            // an n-gram repetition loop on a hard slice ("I'm sorry, I'm sorry,
            // …"). Collapse it like the cohere/granite adapters do (issue #218);
            // fix_loops is identity on clean text, so this is safe for every
            // backend. Prune the looped words too so text and words stay aligned.
            if (!seg.words.empty()) {
                std::vector<std::string> wtexts;
                wtexts.reserve(seg.words.size());
                for (const auto& w : seg.words)
                    wtexts.push_back(w.text);
                const std::vector<int> keep = core_ngram::fix_loops_keep_indices(wtexts);
                if (keep.size() < seg.words.size()) {
                    std::vector<crispasr_session_seg::word> kept;
                    kept.reserve(keep.size());
                    for (int i : keep)
                        kept.push_back(std::move(seg.words[i]));
                    seg.words = std::move(kept);
                }
            }
            seg.text = core_ngram::fix_loops(seg.text);
            merged->segments.push_back(std::move(seg));
        }
        delete part;
    }
    return merged;
}

// Applies the session's resident --punc-model (if any) to a result in place.
// Defined further down next to crispasr_session_set_punc_model.
static void apply_session_punc_model(crispasr_session* s, crispasr_session_result* r);

// PLAN.md §W2/§W5/§W6 for the session ABI.
//
// The session reimplements every backend's transcribe inline and does NOT call
// the CLI adapter, so the hygiene wired into the CLI's merge_segments() reaches
// nothing here — bindings and the server would silently miss it. This is that
// arm.
//
// Runs BEFORE apply_session_punc_model, matching the CLI where merge_segments()
// precedes apply_punc_model(). Surface parity is the point: the two orders
// produce different text (the length cap prefers to cut at a sentence mark, so
// whether punctuation exists yet changes where the cut lands), and this repo
// has a surface-parity harness that would flag the divergence.
//
// `include_merge` is false on the VAD-stitched path — see hygiene_defer_merge.
static void apply_session_hygiene(crispasr_session_result* r, bool include_merge) {
    if (!r || r->segments.empty())
        return;
    // Issue #356: the same time-order check the CLI runs inside
    // merge_segments() and the server runs after its slice-append loop. It sits
    // ABOVE the env gate below on purpose — the hygiene stages are opt-in, but a
    // transcript that comes back out of order is a bug on every configuration,
    // and this is the one place every session result passes through. Reports
    // only; reordering here would hide the producing bug.
    core_time_order::warn_if_backward(r->segments, "session transcribe");
    auto hy = core_seg_hygiene::config_from_env();
    if (!include_merge)
        hy.merge.enabled = false;
    if (!core_seg_hygiene::any_enabled(hy))
        return;

    std::vector<core_seg_hygiene::Seg> view;
    view.reserve(r->segments.size());
    for (const auto& s : r->segments)
        view.push_back({s.text, s.t0, s.t1, 0.0f, false});

    int dropped = 0;
    const auto kept = core_seg_hygiene::apply_all(view, hy, &dropped);

    // Resolve the mapping before mutating, so the bail-out really does leave
    // r->segments untouched (a moved-from vector is not "unchanged").
    std::vector<size_t> pick;
    pick.reserve(kept.size());
    size_t oi = 0;
    for (const auto& k : kept) {
        while (oi < r->segments.size() && r->segments[oi].t0 != k.t0)
            oi++;
        if (oi >= r->segments.size())
            break;
        pick.push_back(oi++);
    }
    if (pick.size() != kept.size())
        return; // unmatched view: keep the originals rather than lose content

    std::vector<crispasr_session_seg> res;
    res.reserve(pick.size());
    for (size_t i = 0; i < pick.size(); i++) {
        crispasr_session_seg seg = std::move(r->segments[pick[i]]);
        seg.text = kept[i].text;
        seg.t1 = kept[i].t1;
        res.push_back(std::move(seg));
    }
    if (dropped > 0 || res.size() != r->segments.size())
        fprintf(stderr, "crispasr[hygiene]: %zu -> %zu segments (%d dropped)\n", r->segments.size(), res.size(),
                dropped);
    r->segments = std::move(res);
}

// Session mirror of the CLI's sole_language() guard (0face104): the C ABI
// reimplements dispatch inline and never routes through the CLI adapters, so
// bindings callers could still ask moonshine for German and get English back
// at rc 0 — the classic three-surface trap. Table mirrors the adapters'
// sole_language() overrides; comparison goes through whisper_lang_id() so
// "german" is caught like "de", raw string compare as the out-of-table
// fallback — the same semantics as examples/cli/crispasr_run.cpp.
static const char* session_sole_language(const std::string& backend, const std::string& model_path) {
    if (backend == "moonshine-onnx")
        return std::strcmp(core_moonshine::language(model_path), "de") == 0 ? "de" : nullptr;
    if (backend == "moonshine" || backend == "moonshine-streaming") {
        // Fine-tune variants (moonshine-base-de etc.) share the arch string, so
        // a session can legitimately hold a non-English moonshine under the
        // plain backend name. A filename hint of a language variant means the
        // en-only claim is not safe — no guard rather than a false reject
        // (mirrors the CLI's filename-detect fix for moonshine-de).
        return std::strcmp(core_moonshine::language(model_path), "en") == 0 ? "en" : nullptr;
    }
#ifdef CA_HAVE_GIGAAM
    // v3 / v4 are Russian-first without a language input; Multilingual-v2
    // (language codes in the GGUF) takes a hint, checked per call.
    if (backend == "gigaam")
        return gigaam_check_language_file(model_path.c_str(), "auto") >= 0 ? nullptr : "ru";
#else
    if (backend == "gigaam")
        return "ru";
#endif
    // Upstream card: English-only preview; zh/de audio yields rough English
    // translations at rc 0 without this (verified 2026-09-02). The diarize
    // sibling is a different checkpoint and is deliberately NOT listed here.
    if (backend == "moss-transcribe")
        return "en";
    return nullptr;
}

static bool session_language_satisfiable(const crispasr_session* s, const char* per_call_lang) {
    const char* sole = session_sole_language(s->backend, s->model_path);
    if (!sole)
        return true;
    // Per-call hint wins over the sticky source_language, matching the
    // precedence transcribe itself uses.
    const std::string want = (per_call_lang && *per_call_lang) ? per_call_lang : s->source_language;
    if (want.empty() || want == "auto")
        return true;
    const int want_id = whisper_lang_id(want.c_str());
    const int have_id = whisper_lang_id(sole);
    const bool same = (want_id != -1 && have_id != -1) ? (want_id == have_id) : (want == sole);
    if (!same) {
        fprintf(stderr,
                "crispasr[session]: backend '%s' is %s-only and cannot transcribe '%s'; "
                "set language to '%s' or 'auto', or pick a multilingual backend\n",
                s->backend.c_str(), sole, want.c_str(), sole);
    }
    return same;
}

CA_EXPORT crispasr_session_result* crispasr_session_transcribe_lang(crispasr_session* s, const float* pcm,
                                                                    int n_samples, const char* language) {
    if (!s || !pcm || n_samples <= 0)
        return nullptr;
    if (!session_language_satisfiable(s, language))
        return nullptr;

    // Best-of-N: run N independent transcriptions and keep the one with the
    // highest average per-token confidence. Whisper handles best_of internally
    // via greedy.best_of, so we only loop externally for non-whisper backends.
    const int n_runs = (s->best_of > 1 && s->backend != "whisper") ? s->best_of : 1;
    if (n_runs <= 1) {
        crispasr_session_result* r = transcribe_autochunk(s, pcm, n_samples, language);
        apply_session_hygiene(r, !s->hygiene_defer_merge);
        apply_session_punc_model(s, r);
        normalize_session_result_utf8(r);
        _fire_segment_callbacks(s, r);
        return r;
    }

    crispasr_session_result* best = nullptr;
    double best_avg_p = -1.0;
    for (int run = 0; run < n_runs; run++) {
        crispasr_session_result* candidate = transcribe_autochunk(s, pcm, n_samples, language);
        if (!candidate)
            continue;
        // Compute average per-word confidence
        double sum_p = 0.0;
        int n_words = 0;
        for (auto& seg : candidate->segments) {
            for (auto& w : seg.words) {
                sum_p += w.p;
                n_words++;
            }
        }
        double avg_p = n_words > 0 ? sum_p / n_words : 0.0;
        if (!best || avg_p > best_avg_p) {
            if (best)
                delete best;
            best = candidate;
            best_avg_p = avg_p;
        } else {
            delete candidate;
        }
    }
    apply_session_hygiene(best, !s->hygiene_defer_merge);
    apply_session_punc_model(s, best);
    normalize_session_result_utf8(best);
    _fire_segment_callbacks(s, best);
    return best;
}

#ifdef CA_HAVE_PARAKEET
// Issue #208 / #89: silence-cut finder + non-JA long-form splitter, ported
// from the CLI adapter (examples/cli/crispasr_backend_parakeet.cpp) so the
// session path bounds the FastConformer encode on long audio instead of
// building one O(T^2) full-length graph.

// The one definition of the #208 progress contract: mirror the pollable
// g_progress atomic, then the per-session callback, in lockstep — every
// long-form path reports through here so the two cannot drift apart (#385
// was exactly that drift: a path that updated neither).
static void session_report_progress(crispasr_session* s, int processed, int total) {
    g_progress.store(total > 0 ? (int)((int64_t)processed * 100 / total) : 0, std::memory_order_relaxed);
    if (s && s->progress_cb)
        s->progress_cb(processed, total, s->progress_ud);
}

// Issue #385: C thunk for parakeet_transcribe_streamed_progress on the LEGACY
// inline paths (CRISPASR_SESSION_UNIFIED_DISPATCH=0, and the JA routes the
// unified branch deliberately does not own). The terminal tick is withheld —
// the single TDT decode runs after the last encoder window — so each caller
// emits (n, n) itself once the decode has returned. Mirrors
// enc_progress_bridge in parakeet_orchestrate.cpp, deliberately: the two
// dispatch surfaces must report identically or the A/B stops meaning anything.
static void session_enc_progress_thunk(int processed, int total, void* ud) {
    auto* sess = static_cast<crispasr_session*>(ud);
    if (processed < total)
        session_report_progress(sess, processed, total);
}

// Issue #208: started(0) / idle(-1) bracket around a long-form run, RAII so
// no exit — early return or failure — can leak a stale percentage to pollers.
struct scoped_session_progress {
    scoped_session_progress() { g_progress.store(0, std::memory_order_relaxed); }
    ~scoped_session_progress() { g_progress.store(-1, std::memory_order_relaxed); }
};

// Normalize a word for boundary-dedup comparison: lowercase + drop ASCII
// punctuation. Non-ASCII bytes (JA / accented text) are kept verbatim.
static std::string parakeet_norm_word(const char* s) {
    std::string o;
    for (const char* p = s; *p; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c < 0x80) {
            if (std::isalnum(c))
                o += (char)std::tolower(c);
        } else {
            o += (char)c;
        }
    }
    return o;
}

// Metadata moves with the exact word selected by window splice/dedup, even
// when several words have identical timestamps. This is private C++ state;
// public opaque-result and POD ABI layouts remain unchanged.
struct parakeet_session_owned_word : crispasr_session_seg::word {
    std::vector<crispasr_session_seg::token> native_tokens;
};

static std::vector<parakeet_session_owned_word> parakeet_session_copy_words(const parakeet_result* r) {
    std::vector<parakeet_session_owned_word> out;
    if (!r)
        return out;
    const auto ranges = core_parakeet_words::token_ranges(r->n_tokens, [&](int i) { return r->tokens[i].text; });
    out.reserve(r->n_words);
    for (int i = 0; i < r->n_words; ++i) {
        parakeet_session_owned_word word;
        word.text = r->words[i].text;
        word.t0 = r->words[i].t0;
        word.t1 = r->words[i].t1;
        word.p = r->words[i].p > 0.0f ? r->words[i].p : 1.0f;
        // A token-less result still retains its words. Never guess ownership
        // if a foreign/inconsistent result did not use native grouping.
        if (ranges.size() == (size_t)r->n_words) {
            for (int ti = ranges[i].first; ti < ranges[i].second; ++ti) {
                const auto& t = r->tokens[ti];
                word.native_tokens.push_back({t.text, t.t0, t.t1, t.p, {}});
            }
        }
        out.push_back(std::move(word));
    }
    return out;
}

// Long-audio transcription that loses no words and adds no duplicates.
//
// Parakeet's bidirectional FastConformer encoder + TDT decoder silently
// DROP whole sections when fed more than ~30 s in one pass — the decoder
// loses track across topic / silence changes (reproducible even at 60 s on
// content that shifts topic). A single full-length pass therefore omits
// large spans of speech. We instead transcribe the audio in short
// OVERLAPPING windows, each well within the reliable range, and merge them:
//
//   * window i covers [pos, pos+chunk]; the next starts `overlap` before the
//     previous window's end, so every instant is covered and every seam
//     region by two windows.
//   * consecutive windows are spliced at the MIDPOINT of their overlap, so
//     each boundary word comes from the window that saw it with the most
//     surrounding context — no section is dropped at a seam.
//   * a final adjacent-duplicate pass removes the at-most-one word that
//     timestamp jitter can double at a splice (genuine immediate repeats,
//     which are >~0.3 s apart, are kept).
//
// Result: one merged segment whose word set is the union of all windows
// (nothing dropped) with no boundary duplication.
static void parakeet_session_chunked_merge(parakeet_context* ctx, const float* samples, int n_samples,
                                           int chunk_samples, int overlap_samples,
                                           std::vector<crispasr_session_seg>& out, crispasr_session* sess = nullptr) {
    const int SR = 16000;
    if (chunk_samples < SR)
        chunk_samples = SR; // 1 s floor
    if (overlap_samples < 0)
        overlap_samples = 0;
    if (overlap_samples >= chunk_samples)
        overlap_samples = chunk_samples / 3;
    const int stride = std::max(SR / 2, chunk_samples - overlap_samples);

    using MWord = parakeet_session_owned_word;
    std::vector<MWord> merged;
    int64_t prev_end_cs = -1;

    for (int pos = 0; pos < n_samples; pos += stride) {
        const int end = std::min(n_samples, pos + chunk_samples);
        const int64_t pos_cs = (int64_t)((double)pos / SR * 100.0);
        parakeet_result* r = parakeet_transcribe_ex(ctx, samples + pos, end - pos, pos_cs);
        if (r) {
            auto window = parakeet_session_copy_words(r);
            if (merged.empty()) {
                for (auto& word : window)
                    merged.push_back(std::move(word));
            } else {
                // Splice at the midpoint of the overlap [pos_cs, prev_end_cs]:
                // drop merged's tail past the midpoint (the new window saw it
                // with more right-context), then CONTINUE from the end of the
                // last word still committed — take new words that end after it
                // (t1 > cont). Continuing by the committed word's end, rather
                // than a strict `t0 >= mid` cut, avoids dropping the one word
                // that can straddle the midpoint. Any resulting near-duplicate
                // is removed by the adjacent-dedup pass below.
                const int64_t mid_cs = (pos_cs + prev_end_cs) / 2;
                while (!merged.empty() && merged.back().t0 >= mid_cs)
                    merged.pop_back();
                const int64_t cont_cs = merged.empty() ? mid_cs : merged.back().t1;
                for (auto& word : window) {
                    if (word.t1 > cont_cs)
                        merged.push_back(std::move(word));
                }
            }
            prev_end_cs = (int64_t)((double)end / SR * 100.0);
            parakeet_result_free(r);
        }
        // Issue #208: report progress after each finished window. `end` is the
        // last input sample this window covered, so it is monotonically
        // non-decreasing and reaches n_samples on the final window.
        session_report_progress(sess, end, n_samples);
        if (end >= n_samples)
            break;
    }

    // Adjacent-duplicate removal (jitter safety at splices).
    std::vector<MWord> dedup;
    dedup.reserve(merged.size());
    for (auto& w : merged) {
        if (!dedup.empty()) {
            const auto& prev = dedup.back();
            if (llabs(w.t0 - prev.t0) < 30 &&
                parakeet_norm_word(prev.text.c_str()) == parakeet_norm_word(w.text.c_str()))
                continue;
        }
        dedup.push_back(std::move(w));
    }
    if (dedup.empty())
        return;

    crispasr_session_seg seg;
    std::string text;
    seg.words.reserve(dedup.size());
    for (auto& w : dedup) {
        if (!text.empty())
            text += ' ';
        text += w.text;
        crispasr_session_seg::word sw;
        sw.text = w.text;
        sw.t0 = w.t0;
        sw.t1 = w.t1;
        sw.p = w.p;
        seg.words.push_back(std::move(sw));
        for (auto& token : w.native_tokens)
            seg.tokens.push_back(std::move(token));
    }
    seg.text = std::move(text);
    seg.t0 = dedup.front().t0;
    seg.t1 = dedup.back().t1;
    out.push_back(std::move(seg));
}

// Issue #257: split ONE coherent parakeet decode into ~seg_seconds session
// segments, snapped to word boundaries. Mirrors the CLI adapter's
// split_result_into_segments so the session API (server / language bindings)
// emits per-segment offsets for an explicit `--chunk-seconds`, instead of one
// giant segment. Group by words and retain the corresponding native tokens;
// text is re-joined with single spaces (non-JA path).
static void parakeet_result_to_session_segs(const parakeet_result* pr, int seg_seconds,
                                            std::vector<crispasr_session_seg>& out) {
    if (!pr)
        return;
    if (pr->n_words <= 0) {
        // No word timings → one segment with whatever text we have.
        crispasr_session_seg seg;
        seg.text = pr->text ? pr->text : "";
        for (int i = 0; i < pr->n_tokens; ++i) {
            const auto& t = pr->tokens[i];
            seg.tokens.push_back({t.text, t.t0, t.t1, t.p, {}});
        }
        if (!seg.tokens.empty()) {
            seg.t0 = seg.tokens.front().t0;
            seg.t1 = seg.tokens.back().t1;
        }
        if (!seg.text.empty() || !seg.tokens.empty())
            out.push_back(std::move(seg));
        return;
    }
    std::vector<int64_t> word_t0;
    word_t0.reserve(pr->n_words);
    for (int i = 0; i < pr->n_words; ++i)
        word_t0.push_back(pr->words[i].t0);
    const std::vector<int> starts = core_segment::group_by_window(word_t0, (int64_t)seg_seconds * 100);
    const auto token_ranges =
        core_parakeet_words::token_ranges(pr->n_tokens, [&](int i) { return pr->tokens[i].text; });
    const bool own_tokens = token_ranges.size() == (size_t)pr->n_words;
    int ti = 0;
    for (size_t si = 0; si < starts.size(); ++si) {
        const int w_begin = starts[si];
        const int w_end = (si + 1 < starts.size()) ? starts[si + 1] : pr->n_words;
        crispasr_session_seg seg;
        std::string text;
        seg.words.reserve(w_end - w_begin);
        for (int wi = w_begin; wi < w_end; ++wi) {
            if (!text.empty())
                text += ' ';
            text += pr->words[wi].text;
            crispasr_session_seg::word sw;
            sw.text = pr->words[wi].text;
            sw.t0 = pr->words[wi].t0;
            sw.t1 = pr->words[wi].t1;
            sw.p = pr->words[wi].p > 0.0f ? pr->words[wi].p : 1.0f;
            seg.words.push_back(std::move(sw));
        }
        seg.text = std::move(text);
        seg.t0 = seg.words.front().t0;
        seg.t1 = seg.words.back().t1;
        // Match shared CLI ownership: a word's final token can share the
        // next word's first frame. Index ranges keep it with its own word;
        // timestamp fallback is only for results without consistent groups.
        const int64_t next_start = (w_end < pr->n_words) ? pr->words[w_end].t0 : INT64_MAX;
        const int token_end = own_tokens ? token_ranges[w_end - 1].second : pr->n_tokens;
        for (; ti < token_end && (own_tokens || pr->tokens[ti].t0 < next_start); ++ti) {
            const auto& t = pr->tokens[ti];
            seg.tokens.push_back({t.text, t.t0, t.t1, t.p, {}});
        }
        out.push_back(std::move(seg));
    }
    // Keep even tokens at INT64_MAX, matching the shared splitter's tail.
    for (; ti < pr->n_tokens && !out.empty(); ++ti) {
        const auto& t = pr->tokens[ti];
        out.back().tokens.push_back({t.text, t.t0, t.t1, t.p, {}});
    }
}
#endif

// Issue #208: explicit chunked-encode transcribe for batch callers.
//
// Forces the Parakeet backend through the bounded long-form path (overlapping
// short-window transcribe-and-merge for non-JA models, streamed encoder for
// the JA-only model) regardless of audio length, so long files transcribe in
// bounded time AND recover the sections a single full-length pass drops.
// `chunk_seconds <= 0` keeps the per-model defaults; otherwise it sets the
// non-JA window length / the JA streamed window. `overlap_seconds < 0` uses
// the default.
//
// For every NON-Parakeet backend the chunk parameters are inert and this is
// exactly equivalent to crispasr_session_transcribe_lang — callers can use
// the chunked entry point uniformly without backend-specific branching.
CA_EXPORT crispasr_session_result* crispasr_session_transcribe_chunked_lang(crispasr_session* s, const float* pcm,
                                                                            int n_samples, int chunk_seconds,
                                                                            int overlap_seconds, const char* language) {
    if (!s || !pcm || n_samples <= 0)
        return nullptr;
    // Set the per-call override and restore it on every exit path so a
    // forced-chunked call never leaks into later auto-path transcribes.
    const int saved_chunk = s->parakeet_force_chunk_seconds;
    const int saved_overlap = s->parakeet_force_overlap_seconds;
    s->parakeet_force_chunk_seconds = chunk_seconds > 0 ? chunk_seconds : 0;
    s->parakeet_force_overlap_seconds = overlap_seconds >= 0 ? overlap_seconds : -1;
    struct ChunkGuard {
        crispasr_session* s;
        int chunk, overlap;
        ~ChunkGuard() {
            s->parakeet_force_chunk_seconds = chunk;
            s->parakeet_force_overlap_seconds = overlap;
        }
    } guard{s, saved_chunk, saved_overlap};
    return crispasr_session_transcribe_lang(s, pcm, n_samples, language);
}

// Language-default convenience wrapper for the chunked entry point.
CA_EXPORT crispasr_session_result* crispasr_session_transcribe_chunked(crispasr_session* s, const float* pcm,
                                                                       int n_samples, int chunk_seconds,
                                                                       int overlap_seconds) {
    return crispasr_session_transcribe_chunked_lang(s, pcm, n_samples, chunk_seconds, overlap_seconds, nullptr);
}

// Issue #208: register a per-session progress callback for long-form
// (chunked) transcription. See crispasr_session.h for the contract.
CA_EXPORT void crispasr_session_set_progress_callback(crispasr_session* s, crispasr_progress_callback cb,
                                                      void* user_data) {
    if (!s)
        return;
    s->progress_cb = cb;
    s->progress_ud = cb ? user_data : nullptr;
}

CA_EXPORT void crispasr_session_set_segment_callback(crispasr_session* s, crispasr_segment_callback cb,
                                                     void* user_data) {
    if (!s)
        return;
    s->segment_cb = cb ? cb : _default_segment_cb;
    s->segment_ud = cb ? user_data : s;
}

CA_EXPORT void crispasr_session_set_token_callback(crispasr_session* s, crispasr_token_callback cb, void* user_data) {
    if (!s)
        return;
    s->token_cb = cb ? cb : _default_token_cb;
    s->token_ud = cb ? user_data : s;
}

static crispasr_session_result* transcribe_single(crispasr_session* s, const float* pcm, int n_samples,
                                                  const char* language) {
    const std::string lang = (language && *language) ? language : "en";
    const bool lang_set = (language && *language);
    // The language of the call wins over that of the session. Empty if neither names one, or for "auto".
    std::string source_lang = lang_set ? lang : s->source_language;
    if (source_lang == "auto")
        source_lang.clear();

    // §5.26.2 — Hotword injection for LLM backends. Temporarily prepend
    // the hotword phrasing to s->ask so every LLM dispatch path picks it
    // up through the existing ask-prompt injection. Parakeet CTC/TDT
    // hotwords are applied directly via parakeet_set_hotwords() in
    // crispasr_session_set_hotwords() — no ask-prompt injection needed.
    // Qwen3 follows the CLI system-turn hint so hotwords never suppress its
    // forced-language assistant prefill (#488).
    if (s->tinyasr_model) {
        std::vector<crispasr_tinyasr::Segment> decoded;
        std::string error;
        const std::string context = s->ask.empty() ? s->hotwords : s->ask + " " + s->hotwords;
        if (!s->tinyasr_model->transcribe(pcm, n_samples, source_lang, s->beam_size, context, decoded, error)) {
            fprintf(stderr, "crispasr[tinyasr]: %s\n", error.c_str());
            return nullptr;
        }
        auto result = std::make_unique<crispasr_session_result>();
        result->backend = s->backend;
        for (auto& piece : decoded) {
            if (piece.words.empty()) {
                if (!result->segments.empty())
                    result->segments.back().text += piece.text;
                continue;
            }
            crispasr_session_seg segment;
            segment.text = std::move(piece.text);
            segment.t0 = piece.words.front().start_cs;
            segment.t1 = piece.words.back().end_cs;
            for (auto& word : piece.words) {
                segment.words.push_back({std::move(word.text), word.start_cs, word.end_cs, -1.0f, {}});
            }
            result->segments.push_back(std::move(segment));
        }
        session_report_progress(s, n_samples, n_samples);
        return result.release();
    }

    const bool qwen3_system_hotwords = s->backend == "qwen3";
    // lfm3-audio (#743): s->ask REPLACES its trained "Perform ASR in <lang>."
    // system prompt, so a hotword-only ask would strip the ASR instruction.
    // The model has no context-biasing prompt format; hotwords are not
    // injected (the CLI adapter has no hotword path either).
    const bool lfm3_no_hotwords = s->backend == "lfm3-audio";
    const bool hotwords_in_ask = !s->hotwords.empty() && !qwen3_system_hotwords && !lfm3_no_hotwords;
    std::string saved_ask;
    if (hotwords_in_ask) {
        saved_ask = s->ask;
        const std::string hw_hint = "The following words may appear in the audio: " + s->hotwords + ". ";
        s->ask = s->ask.empty() ? hw_hint : hw_hint + s->ask;
    }
    // Scope guard: restore original ask on all exit paths.
    struct AskGuard {
        crispasr_session* s;
        std::string* saved;
        bool active;
        ~AskGuard() {
            if (active)
                s->ask = std::move(*saved);
        }
    } ask_guard{s, &saved_ask, hotwords_in_ask};

    auto* r = new crispasr_session_result();
    r->backend = s->backend;

    if (s->backend == "whisper" && s->whisper_ctx) {
        // Beam search vs greedy. The session API's sticky `beam_size`
        // selects the strategy: > 1 → beam search with that width;
        // otherwise stay greedy and let `best_of` drive sampling
        // breadth (best_of and beam_size are alternative knobs in
        // upstream whisper.cpp — beam search uses `beam_search.beam_size`,
        // greedy uses `greedy.best_of`).
        // GBNF grammar-constrained sampling requires beam search per
        // whisper.cpp — fall back to beam=5 when the user enabled
        // grammar but left beam_size at its default 1. Otherwise use
        // beam search only when the user explicitly asked for it.
        const bool use_beam = s->beam_size > 1 || s->grammar_active;
        whisper_full_params wparams =
            whisper_full_default_params(use_beam ? CRISPASR_SAMPLING_BEAM_SEARCH : CRISPASR_SAMPLING_GREEDY);
        wparams.print_progress = false;
        wparams.print_realtime = false;
        wparams.print_timestamps = false;
        wparams.print_special = false;
        wparams.n_threads = s->n_threads;
        if (use_beam) {
            // Honour the user's explicit beam_size when set; otherwise
            // pick a sensible default (5) so grammar-constrained
            // sampling has enough beam width to be useful.
            wparams.beam_search.beam_size = s->beam_size > 1 ? s->beam_size : 5;
        } else if (s->best_of > 1) {
            // Best-of-N for whisper greedy sampling.
            wparams.greedy.best_of = s->best_of;
        }
        // Per-call language hint wins; sticky source_language is the
        // fallback (PLAN #59 unblock).
        if (lang_set)
            wparams.language = lang.c_str();
        else if (!s->source_language.empty())
            wparams.language = s->source_language.c_str();
        // Sticky --translate toggle (PLAN #59 unblock); whisper's
        // wparams.translate also activates the EN target language.
        if (s->translate)
            wparams.translate = true;
        // Decoder-fallback thresholds — write the sticky session
        // values into wparams on every dispatch so a slider tweak
        // takes effect on the next transcribe. Defaults match
        // whisper_full_default_params, so a user who never touches
        // the AdvancedOptions UI sees identical behaviour to the
        // stock library.
        wparams.entropy_thold = s->entropy_thold;
        wparams.logprob_thold = s->logprob_thold;
        wparams.no_speech_thold = s->no_speech_thold;
        wparams.temperature_inc = s->temperature_inc;
        // Alt-token capture (greedy decode only). 0 = off. The whisper
        // backend writes top-N runners-up onto each chosen token so
        // session_result_word_alt_* can surface them for ambiguous
        // word tap-to-pick UIs.
        wparams.alt_n = s->alt_n;
        // We need token-level data to build the per-word records below
        // (whisper otherwise reports only segment text). Token
        // timestamps are cheap once whisper_full has the tokens
        // resident; turn them on unconditionally on the session path
        // so word-level UIs work the same way they do for parakeet /
        // canary.
        wparams.token_timestamps = true;
        // Whisper text-suppression + prompt-carry extras. All three
        // map directly onto wparams; an empty regex passes nullptr
        // (whisper's "no suppression" sentinel) instead of an empty
        // string so wparams.suppress_regex doesn't end up pointing
        // at a heap blob with zero length.
        wparams.suppress_nst = s->whisper_suppress_nst;
        wparams.carry_initial_prompt = s->whisper_carry_initial_prompt;
        wparams.suppress_regex = s->whisper_suppress_regex.empty() ? nullptr : s->whisper_suppress_regex.c_str();
        // GBNF grammar-constrained sampling (whisper-only). The
        // `grammar_rules_ptrs` vector and the parsed rules it points
        // into both live on the session struct so they outlive the
        // whisper_full call.
        if (s->grammar_active) {
            wparams.grammar_rules = s->grammar_rules_ptrs.data();
            wparams.n_grammar_rules = s->grammar_rules_ptrs.size();
            wparams.i_start_rule = s->grammar_root_rule_id;
            wparams.grammar_penalty = s->grammar_penalty;
            wparams.grammar_strict = s->grammar_strict;
        }

        if (s->audio_ctx > 0) {
            wparams.audio_ctx = s->audio_ctx;
        }
        if (s->max_new_tokens > 0) {
            wparams.max_tokens = s->max_new_tokens;
        }

        // Set progress callback — writes to the module-level atomic so
        // Dart can poll via crispasr_get_progress().
        g_progress.store(0, std::memory_order_relaxed);
        static auto progress_cb = [](struct whisper_context*, struct whisper_state*, int progress, void*) {
            g_progress.store(progress, std::memory_order_relaxed);
        };
        wparams.progress_callback = progress_cb;
        wparams.progress_callback_user_data = nullptr;

        if (whisper_full(s->whisper_ctx, wparams, pcm, n_samples) != 0) {
            g_progress.store(-1, std::memory_order_relaxed);
            delete r;
            return nullptr;
        }
        g_progress.store(-1, std::memory_order_relaxed);
        const int n = whisper_full_n_segments(s->whisper_ctx);
        for (int i = 0; i < n; ++i) {
            crispasr_session_seg seg;
            const char* t = whisper_full_get_segment_text(s->whisper_ctx, i);
            if (t)
                seg.text = t;
            seg.t0 = whisper_full_get_segment_t0(s->whisper_ctx, i);
            seg.t1 = whisper_full_get_segment_t1(s->whisper_ctx, i);
            seg.no_speech_prob = whisper_full_get_segment_no_speech_prob(s->whisper_ctx, i);

            // Convert whisper's per-token output into the unified
            // ca_token_record shape and run it through
            // emit_words_from_tokens — same grouping logic the
            // parakeet/canary paths use. Special / EOT / timestamp
            // tokens are filtered so they don't appear as garbage
            // words. When alt_n > 0, each content token also carries
            // its top-N runner-up candidates which flow through to
            // word.alts (attached to the word's first content token).
            const int n_tok = whisper_full_n_tokens(s->whisper_ctx, i);
            std::vector<ca_token_record> toks;
            toks.reserve((size_t)std::max(0, n_tok));
            for (int j = 0; j < n_tok; ++j) {
                const whisper_token_data td = whisper_full_get_token_data(s->whisper_ctx, i, j);
                if (td.id >= whisper_token_eot(s->whisper_ctx)) {
                    continue; // skip EOT / timestamp / lang / special tokens
                }
                const char* ttext = whisper_full_get_token_text(s->whisper_ctx, i, j);
                if (!ttext || ttext[0] == '\0') {
                    continue;
                }
                ca_token_record rec;
                rec.text = ttext;
                rec.t0 = td.t0;
                rec.t1 = td.t1;
                rec.p = td.p;
                const int n_alts = whisper_full_get_token_n_alts(s->whisper_ctx, i, j);
                if (n_alts > 0) {
                    rec.alts.reserve((size_t)n_alts);
                    for (int k = 0; k < n_alts; ++k) {
                        const whisper_token alt_id = whisper_full_get_token_alt_id(s->whisper_ctx, i, j, k);
                        const float alt_p = whisper_full_get_token_alt_p(s->whisper_ctx, i, j, k);
                        const char* alt_text = whisper_token_to_str(s->whisper_ctx, alt_id);
                        crispasr_session_seg::word_alt wa;
                        wa.text = alt_text ? alt_text : "";
                        wa.p = alt_p;
                        rec.alts.push_back(std::move(wa));
                    }
                }
                toks.push_back(std::move(rec));
            }
            _fire_token_callbacks(s, toks);
            seg.words = emit_words_from_tokens(toks);
            seg.tokens = std::move(toks);
            r->segments.push_back(std::move(seg));
        }
        // Record the acoustic language whisper auto-detected on this pass so
        // crispasr_session_detected_language can surface it (ISO-639-1). The
        // id indexes whisper's static language table; whisper_lang_str returns
        // a pointer into that table (nothing to free).
        {
            const int lang_id = whisper_full_lang_id(s->whisper_ctx);
            const char* code = lang_id >= 0 ? whisper_lang_str(lang_id) : nullptr;
            s->detected_lang = code ? code : "";
        }
        return r;
    }
#ifdef CA_HAVE_PARAKEET
    if (s->backend == "parakeet" && s->parakeet_ctx) {
        if (parakeet_is_english_only(s->parakeet_ctx) && !s->source_language.empty() && s->source_language != "auto" &&
            s->source_language != "en")
            fprintf(stderr, "crispasr[phonon2]: English-only model; language=%s cannot be honoured\n",
                    s->source_language.c_str());
        // Issue #257: apply the caller-chosen local-attention window (NeMo
        // rel_pos_local_attn) before decoding. INT_MIN = unset (model default).
        if (s->parakeet_att_context_left != INT_MIN && s->parakeet_att_context_right != INT_MIN) {
            parakeet_set_att_context(s->parakeet_ctx, s->parakeet_att_context_left, s->parakeet_att_context_right);
        }
        // Improvements Phase 1: unified dispatch — run the SAME orchestration as
        // the CLI backend adapter (parakeet_transcribe_segments) rather than the
        // divergent inline path below, so a fix/feature lands on every surface at
        // once. Default ON (F3) — verified byte-identical to the inline path on
        // parakeet (short + 225 s). CRISPASR_SESSION_UNIFIED_DISPATCH=0 selects the
        // legacy inline path for A/B.
        const bool _unified = [] {
            const char* e = getenv("CRISPASR_SESSION_UNIFIED_DISPATCH");
            return !(e && e[0] == '0'); // default on; only an explicit "0" disables
        }();
        const bool is_ja = parakeet_vocab_is_japanese(s->parakeet_ctx) != 0;
        // The shared orchestrator owns the non-JA long-form repair from #350.
        // Keep JA on the established slice/gap-fill path until that path is
        // deliberately hoisted too; routing JA through the generic streamed
        // branch loses the interior-content guarantee from issue #89.
        // Issue #605: Haas-ja takes its upstream long-form recipe, which lives
        // in the shared orchestrator, not the parakeet-ja slice path below.
        if (_unified && (!is_ja || parakeet_uses_haas_longform(s->parakeet_ctx))) {
            parakeet_orchestrate_opts oo;
            oo.chunk_seconds_explicit = s->parakeet_force_chunk_seconds > 0;
            oo.chunk_seconds = s->parakeet_force_chunk_seconds > 0 ? s->parakeet_force_chunk_seconds : 0;
            // Issue #350: >= 0 means the caller came through
            // crispasr_session_transcribe_chunked[_lang]; 0 is its documented
            // "use per-model defaults", NOT "not chunked". Collapsing the two
            // would route an explicitly chunked long-form request to one
            // unbounded full-length pass.
            oo.chunked_requested = s->parakeet_force_chunk_seconds >= 0;
            oo.chunk_overlap_seconds =
                s->parakeet_force_overlap_seconds >= 0 ? (float)s->parakeet_force_overlap_seconds : 2.0f;
            oo.no_prints = false;
            // Issue #385: the unified dispatch dropped the #208 progress
            // contract — neither s->progress_cb nor the pollable g_progress
            // atomic was touched, so chunked long-form callers saw 0 % until
            // return. The orchestrator invokes on_progress on the calling
            // thread, inside this call, so capturing `s` is safe.
            oo.on_progress = [s](int done, int total) { session_report_progress(s, done, total); };
            scoped_session_progress prog;
            for (auto& ps : parakeet_transcribe_segments(s->parakeet_ctx, pcm, n_samples, 0, is_ja, oo)) {
                crispasr_session_seg seg;
                seg.text = std::move(ps.text);
                seg.t0 = ps.t0;
                seg.t1 = ps.t1;
                seg.words.reserve(ps.words.size());
                for (auto& w : ps.words) {
                    crispasr_session_seg::word sw;
                    sw.text = std::move(w.text);
                    sw.t0 = w.t0;
                    sw.t1 = w.t1;
                    sw.p = w.p > 0.0f ? w.p : 1.0f;
                    seg.words.push_back(std::move(sw));
                }
                for (auto& t : ps.tokens)
                    seg.tokens.push_back({std::move(t.text), t.t0, t.t1, t.p, {}});
                r->segments.push_back(std::move(seg));
            }
            return r;
        }
        // Issue #89 (JA long audio): mirror of the CLI default — energy-minima
        // slices at most `cap_s` long (the JA encoder collapses past ~12 s of
        // context on real speech), one exact single pass per slice, then a
        // gap-fill second pass re-transcribing any span >=1 s the first pass
        // left empty inside a slice (the encoder blanks an utterance whenever
        // enough context follows it; the same span decodes verbatim in
        // isolation). See examples/cli/crispasr_run.cpp gap-fill for the
        // measured numbers (97/97/96 % recall vs 53-62 % streamed).
        auto transcribe_ja_sliced = [&](const float* audio, int n, int sr, int cap_s) -> crispasr_session_seg {
            int64_t min_gap_cs = 100;
            if (const char* e = getenv("CRISPASR_GAP_FILL_MIN_CS"))
                min_gap_cs = std::max((int64_t)30, (int64_t)atoi(e));
            // #605: same policy as the CLI (src/core/gap_fill_policy.h). Haas-ja
            // (KDA predictor) has no #89 drop and defaults off; a recovery must
            // clear the confidence gate; a refill repeating the word at the
            // seam is dropped.
            const bool gap_fill = core_gap_fill::enabled(!parakeet_predictor_is_kda(s->parakeet_ctx));
            const float min_conf = core_gap_fill::min_run_confidence();
            constexpr int64_t kEdgePadCs = 20;
            constexpr int64_t kCoverSlopCs = 30;

            const auto slices = crispasr_energy_chunk_slices(audio, n, sr, cap_s, 2.0f);
            std::vector<parakeet_session_owned_word> words;
            auto run_window = [&](int w0, int w1, int64_t t0_cs, std::vector<parakeet_session_owned_word>& out) {
                parakeet_result* pr = parakeet_transcribe_ex(s->parakeet_ctx, audio + w0, w1 - w0, t0_cs);
                if (!pr)
                    return;
                auto window = parakeet_session_copy_words(pr);
                for (auto& word : window)
                    out.push_back(std::move(word));
                parakeet_result_free(pr);
            };
            for (size_t si = 0; si < slices.size(); ++si) {
                const auto& sl = slices[si];
                std::vector<parakeet_session_owned_word> sw;
                run_window(sl.start, sl.end, sl.t0_cs, sw);
                // Gap-fill rounds within this slice.
                for (int round = 0; gap_fill && round < 2; ++round) {
                    std::vector<std::pair<int64_t, int64_t>> merged;
                    std::vector<std::pair<int64_t, std::string>> seam;
                    {
                        std::vector<std::pair<int64_t, int64_t>> cov;
                        for (const auto& w : sw) {
                            cov.push_back({w.t0, std::max(w.t1, w.t0 + 1)});
                            seam.push_back({w.t0, core_gap_fill::norm_word(w.text)});
                        }
                        std::sort(cov.begin(), cov.end());
                        for (auto& iv : cov) {
                            if (!merged.empty() && iv.first <= merged.back().second + kCoverSlopCs)
                                merged.back().second = std::max(merged.back().second, iv.second);
                            else
                                merged.push_back(iv);
                        }
                    }
                    std::vector<std::pair<int64_t, int64_t>> gaps;
                    int64_t cursor = sl.t0_cs;
                    for (auto& iv : merged) {
                        if (iv.first - cursor >= min_gap_cs)
                            gaps.push_back({cursor, iv.first});
                        cursor = std::max(cursor, iv.second);
                    }
                    if (sl.t1_cs - cursor >= min_gap_cs)
                        gaps.push_back({cursor, sl.t1_cs});
                    if (gaps.empty())
                        break;
                    bool recovered = false;
                    for (auto& g : gaps) {
                        const int64_t win0_cs = std::max(sl.t0_cs, g.first - kEdgePadCs);
                        const int64_t win1_cs = std::min(sl.t1_cs, g.second + kEdgePadCs);
                        const int w0 = std::max(0, (int)(win0_cs * sr / 100));
                        const int w1 = std::min(n, (int)(win1_cs * sr / 100));
                        if (w1 - w0 < sr / 4)
                            continue;
                        std::vector<parakeet_session_owned_word> fw;
                        run_window(w0, w1, win0_cs, fw);
                        std::vector<parakeet_session_owned_word> run;
                        for (auto& w : fw) {
                            const int64_t mid = (w.t0 + w.t1) / 2;
                            if (mid < g.first - kCoverSlopCs || mid >= g.second + kCoverSlopCs)
                                continue;
                            bool covered = false;
                            for (const auto& iv : merged)
                                if (mid >= iv.first && mid < iv.second) {
                                    covered = true;
                                    break;
                                }
                            if (covered ||
                                core_gap_fill::is_seam_duplicate(w.t0, core_gap_fill::norm_word(w.text), seam))
                                continue;
                            run.push_back(std::move(w));
                        }
                        std::vector<float> conf;
                        for (const auto& w : run)
                            for (const auto& tk : w.native_tokens)
                                if (!core_gap_fill::is_blank(tk.text))
                                    conf.push_back(tk.p);
                        if (run.empty() || !core_gap_fill::run_is_confident(conf, min_conf))
                            continue;
                        for (auto& w : run) {
                            seam.push_back({w.t0, core_gap_fill::norm_word(w.text)});
                            sw.push_back(std::move(w));
                        }
                        recovered = true;
                    }
                    if (!recovered)
                        break;
                    std::sort(sw.begin(), sw.end(),
                              [](const crispasr_session_seg::word& a, const crispasr_session_seg::word& b) {
                                  return a.t0 < b.t0;
                              });
                }
                for (auto& w : sw)
                    words.push_back(std::move(w));
                // Issue #385: report through the shared helper so the pollable
                // g_progress atomic moves in lockstep with the callback — this
                // path used to fire the callback alone, leaving Dart-style
                // pollers at 0 % for the whole JA run. Units are slices, not
                // samples (pre-existing on this path).
                session_report_progress(s, (int)si + 1, (int)slices.size());
            }
            std::sort(
                words.begin(), words.end(),
                [](const crispasr_session_seg::word& a, const crispasr_session_seg::word& b) { return a.t0 < b.t0; });
            crispasr_session_seg seg;
            for (const auto& w : words) {
                if (w.text.empty())
                    continue;
                if (!seg.text.empty()) {
                    const unsigned char prev_last = (unsigned char)seg.text.back();
                    const unsigned char cur_first = (unsigned char)w.text[0];
                    // CJK boundaries take no space (>= 0xE0 lead byte = 3-byte
                    // UTF-8: kana / CJK / hangul); latin words usually carry a
                    // leading space from the tokenizer already.
                    if (cur_first != ' ' && prev_last < 0xE0 && cur_first < 0xE0)
                        seg.text += ' ';
                }
                seg.text += w.text;
            }
            if (!seg.text.empty() && seg.text[0] == ' ')
                seg.text.erase(0, 1);
            if (!words.empty()) {
                seg.t0 = words.front().t0;
                seg.t1 = words.back().t1;
            }
            seg.words.reserve(words.size());
            for (auto& word : words) {
                for (auto& token : word.native_tokens)
                    seg.tokens.push_back(std::move(token));
                seg.words.push_back(std::move(word));
            }
            return seg;
        };

        // Issue #208: the session path used to call parakeet_transcribe_ex,
        // routing the WHOLE buffer through one full-length FastConformer
        // encode. Two problems on long audio: (1) the encoder's
        // relative-position self-attention is O(T^2) in T_enc, so the single
        // graph grinds for minutes on Metal (looks like a hang); (2) far worse
        // for accuracy, the TDT decoder silently DROPS whole sections of
        // speech once the input exceeds ~30 s — it loses track across topic /
        // silence changes (reproducible even at 60 s), so a single pass omits
        // large spans of words.
        //
        // Fix: transcribe long audio in short OVERLAPPING windows that stay in
        // the model's reliable range and merge them
        // (parakeet_session_chunked_merge) — every section is covered, seams
        // are spliced at the overlap midpoint, and a dedup pass removes any
        // jitter-doubled boundary word. JA-only models (single-pass collapses
        // on long audio, #89) use the overlapping streamed encoder instead.
        // Audio up to one window is a single exact pass (unchanged).
        const int SR = 16000;
        // JA-model detection matches the CLI adapter (is_ja_model_). Issue #257:
        // detect by vocab CONTENT, not size — small-vocab English models
        // (parakeet-tdt-1.1b, vocab 1024) were misclassified as Japanese.
        int chunk_s = 20;       // non-JA overlapping-window length (s)
        int overlap_s = 8;      // window overlap (s)
        int stream_chunk_s = 0; // JA streamed window (s); 0 = library per-model default
        int stream_overlap_s = 2;
        int single_pass_max_s = 0; // escape hatch: force one exact pass up to N s (0 = off)
        if (const char* e = getenv("CRISPASR_PARAKEET_CHUNK_SECONDS"))
            chunk_s = std::max(4, atoi(e));
        if (const char* e = getenv("CRISPASR_PARAKEET_CHUNK_OVERLAP"))
            overlap_s = std::max(0, atoi(e));
        if (const char* e = getenv("CRISPASR_PARAKEET_STREAM_CHUNK"))
            stream_chunk_s = std::max(2, atoi(e));
        if (const char* e = getenv("CRISPASR_PARAKEET_STREAM_OVERLAP"))
            stream_overlap_s = std::max(0, atoi(e));
        if (const char* e = getenv("CRISPASR_PARAKEET_STREAM_THRESHOLD"))
            single_pass_max_s = std::max(0, atoi(e));

        // Explicit per-call chunked request (issue #208 option 1, via
        // crispasr_session_transcribe_chunked[_lang]) forces the bounded path
        // regardless of length and sizes the window (chunk_seconds → window
        // length / JA streamed window; overlap_seconds → window overlap).
        const bool force_chunked = s->parakeet_force_chunk_seconds >= 0;
        if (force_chunked) {
            if (s->parakeet_force_chunk_seconds > 0) {
                chunk_s = std::max(4, s->parakeet_force_chunk_seconds);
                stream_chunk_s = s->parakeet_force_chunk_seconds;
            }
            if (s->parakeet_force_overlap_seconds >= 0) {
                overlap_s = s->parakeet_force_overlap_seconds;
                stream_overlap_s = s->parakeet_force_overlap_seconds;
            }
        }

        // A single exact pass is used only for audio that fits in one window
        // (or up to the explicit single_pass_max_s escape hatch). Anything
        // longer is chunked, since the decoder drops sections past ~one window.
        const int64_t chunk_samp = (int64_t)chunk_s * SR;
        bool use_single_pass;
        if (force_chunked)
            use_single_pass = false;
        else if (single_pass_max_s > 0)
            use_single_pass = (int64_t)n_samples <= (int64_t)single_pass_max_s * SR;
        else
            use_single_pass = (int64_t)n_samples <= chunk_samp;

        // Issue #257: an EXPLICIT --chunk-seconds request via the session API
        // (crispasr_session_transcribe_chunked → server / language bindings)
        // mirrors the CLI adapter: one coherent internal-streamed decode at the
        // model's quality window (complete text, bounded VRAM — small encoder
        // windows degrade this full-attention FastConformer), then group the
        // words into ~N-second OUTPUT segments. This replaces the one-merged-
        // segment overlapping-window path for the explicit non-JA case, so the
        // wrappers get per-segment offsets like the CLI. STREAM_CHUNK still
        // overrides the encoder window for power users.
        if (force_chunked && !is_ja && s->parakeet_force_chunk_seconds > 0) {
            int enc_window = 0; // 0 → library quality default (30 s non-JA)
            if (const char* e = getenv("CRISPASR_PARAKEET_STREAM_CHUNK"))
                enc_window = std::max(2, atoi(e));
            const int ov = s->parakeet_force_overlap_seconds >= 0 ? s->parakeet_force_overlap_seconds : 2;
            scoped_session_progress prog;
            parakeet_result* pr = parakeet_transcribe_streamed_progress(s->parakeet_ctx, pcm, n_samples, 0, enc_window,
                                                                        ov, &session_enc_progress_thunk, s);
            if (!pr) {
                delete r;
                return nullptr;
            }
            parakeet_result_to_session_segs(pr, s->parakeet_force_chunk_seconds, r->segments);
            parakeet_result_free(pr);
            session_report_progress(s, n_samples, n_samples); // #385: 100 % once the decode is in
            return r;
        }

        // non-JA long audio (no explicit --chunk-seconds) → overlapping-window
        // merge (no dropped sections, no boundary duplicates). Emits one merged
        // segment (the #208 batch-caller contract).
        if (!use_single_pass && !is_ja) {
            scoped_session_progress prog; // issue #208: pollers see "started"; idle again on return
            parakeet_session_chunked_merge(s->parakeet_ctx, pcm, n_samples, chunk_s * SR, overlap_s * SR, r->segments,
                                           s);
            return r;
        }

        // JA long audio → capped-slice single-pass + gap-fill (issue #89
        // mirror of the CLI default; CRISPASR_PARAKEET_VAD_SLICE_CAP=0
        // reverts to the old streamed path, an explicit chunked request via
        // crispasr_session_transcribe_chunked keeps the caller's sizing).
        int ja_cap_s = 12;
        if (const char* e = getenv("CRISPASR_PARAKEET_VAD_SLICE_CAP"))
            ja_cap_s = std::max(0, atoi(e));
        if (!use_single_pass && is_ja && ja_cap_s > 0 && !force_chunked) {
            scoped_session_progress prog;
            r->segments.push_back(transcribe_ja_sliced(pcm, n_samples, SR, ja_cap_s));
            return r;
        }

        // JA long audio (streamed fallback); short audio → the exact single pass.
        // Issue #385: this is where a CHUNKED JA call lands — force_chunked
        // excludes the sliced branch above — so it is the JA half of the same
        // silent-progress bug, and reports per encoder window like every other
        // streamed route. The single exact pass has no windows and stays silent.
        // The started(0)/idle(-1) bracket is scoped to the STREAMED arm only:
        // the short-audio single pass reported nothing before this change and
        // must keep reporting nothing, or a poller starts seeing 0 % on calls
        // that were previously idle throughout.
        parakeet_result* pr = nullptr;
        if (!use_single_pass && is_ja) {
            scoped_session_progress ja_prog;
            pr = parakeet_transcribe_streamed_progress(s->parakeet_ctx, pcm, n_samples, 0, stream_chunk_s,
                                                       stream_overlap_s, &session_enc_progress_thunk, s);
            if (pr)
                session_report_progress(s, n_samples, n_samples);
        } else {
            pr = parakeet_transcribe_ex(s->parakeet_ctx, pcm, n_samples, 0);
        }
        if (!pr) {
            delete r;
            return nullptr;
        }

        // Parakeet produces one logical segment covering the whole input;
        // we package word-level timings into a single segment for the
        // unified shape.
        crispasr_session_seg seg;
        seg.text = pr->text ? pr->text : "";
        if (pr->n_words > 0) {
            seg.t0 = pr->words[0].t0;
            seg.t1 = pr->words[pr->n_words - 1].t1;
            seg.words.reserve(pr->n_words);
            for (int i = 0; i < pr->n_words; ++i) {
                crispasr_session_seg::word w;
                w.text = pr->words[i].text;
                w.t0 = pr->words[i].t0;
                w.t1 = pr->words[i].t1;
                // Mean of sub-word token softmax probs (parakeet.cpp word
                // grouping). 0 if the word came from no-token source.
                w.p = pr->words[i].p > 0.0f ? pr->words[i].p : 1.0f;
                seg.words.push_back(std::move(w));
            }
        }
        for (int i = 0; i < pr->n_tokens; ++i) {
            const auto& t = pr->tokens[i];
            seg.tokens.push_back({t.text, t.t0, t.t1, t.p, {}});
        }
        r->segments.push_back(std::move(seg));
        parakeet_result_free(pr);
        return r;
    }
#endif
#ifdef CA_HAVE_GIGAAM
    if (s->backend == "gigaam" && s->gigaam_ctx) {
        // GigaAM-v3 / v4 have no language input, so the sticky
        // source_language is not a steering knob for them; it is ignored on
        // purpose. Multilingual-v2 takes it as its hint: the per-call language
        // wins, then the sticky one, then "auto".
        // The transducer's per-frame symbol cap is this backend's only decode
        // knob — forward it here too, not just in the CLI adapter (#292: a fix
        // made in one surface never reaches bindings/server).
        gigaam_set_max_symbols(s->gigaam_ctx, s->max_new_tokens);
        if (gigaam_n_languages(s->gigaam_ctx) > 0) {
            const char* hint = lang_set ? language : (s->source_language.empty() ? "auto" : s->source_language.c_str());
            if (gigaam_set_language(s->gigaam_ctx, hint) != 0) {
                delete r;
                return nullptr;
            }
        }
        gigaam_result* gr = gigaam_transcribe_ex(s->gigaam_ctx, pcm, n_samples, 0);
        if (!gr) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = gr->text ? gr->text : "";
        if (gr->n_words > 0) {
            seg.t0 = gr->words[0].t0;
            seg.t1 = gr->words[gr->n_words - 1].t1;
            seg.words.reserve(gr->n_words);
            for (int i = 0; i < gr->n_words; ++i) {
                crispasr_session_seg::word w;
                w.text = gr->words[i].text;
                w.t0 = gr->words[i].t0;
                w.t1 = gr->words[i].t1;
                w.p = gr->words[i].p > 0.0f ? gr->words[i].p : 1.0f;
                seg.words.push_back(std::move(w));
            }
        }
        r->segments.push_back(std::move(seg));
        gigaam_result_free(gr);
        return r;
    }
#endif
#ifdef CA_HAVE_XASR
    if (s->backend == "xasr" && s->xasr_ctx) {
        // X-ASR hears zh + en itself; source_language is not a steering knob here.
        char* text = xasr_transcribe(s->xasr_ctx, pcm, n_samples);
        if (!text) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = text;
        seg.t0 = 0;
        seg.t1 = (int64_t)n_samples * 100 / 16000;
        free(text);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_DOLPHIN
    if (s->backend == "dolphin" && s->dolphin_ctx) {
        // Dolphin's language is two-level: "zh" (region predicted) or "zh-SICHUAN"
        // (both forced); empty lets the decoder predict both, as upstream does.
        std::string lang, region;
        if (!source_lang.empty()) {
            const size_t dash = source_lang.find('-');
            lang = source_lang.substr(0, dash);
            if (dash != std::string::npos)
                region = source_lang.substr(dash + 1);
        }
        dolphin_result* dr =
            dolphin_transcribe_ex(s->dolphin_ctx, pcm, n_samples, lang.empty() ? nullptr : lang.c_str(),
                                  region.empty() ? nullptr : region.c_str());
        if (!dr) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = dr->text ? dr->text : "";
        seg.t0 = 0;
        seg.t1 = (int64_t)n_samples * 100 / 16000;
        r->segments.push_back(std::move(seg));
        dolphin_result_free(dr);
        return r;
    }
#endif
#ifdef CA_HAVE_NEMOTRON
    if (s->backend == "nemotron" && s->nemotron_ctx) {
        nemotron_set_language(s->nemotron_ctx, source_lang.empty() ? "auto" : source_lang.c_str());
        nemotron_result* nr = nemotron_transcribe_ex(s->nemotron_ctx, pcm, n_samples, 0);
        if (!nr) {
            delete r;
            return nullptr;
        }

        // Nemotron produces one logical segment covering the whole input;
        // we package word-level timings into a single segment for the
        // unified shape.
        crispasr_session_seg seg;
        seg.text = core_nemotron_text::strip_lang_tags(nr->text ? nr->text : "");
        if (nr->n_words > 0) {
            seg.t0 = nr->words[0].t0;
            seg.t1 = nr->words[nr->n_words - 1].t1;
            seg.words.reserve(nr->n_words);
            for (int i = 0; i < nr->n_words; ++i) {
                crispasr_session_seg::word w;
                w.text = core_nemotron_text::strip_lang_tags(nr->words[i].text);
                if (w.text.empty())
                    continue;
                w.t0 = nr->words[i].t0;
                w.t1 = nr->words[i].t1;
                w.p = nr->words[i].p > 0.0f ? nr->words[i].p : 1.0f;
                seg.words.push_back(std::move(w));
            }
        }
        r->segments.push_back(std::move(seg));
        nemotron_result_free(nr);
        return r;
    }
#endif

    // Backends below all return a `char * malloc`'d transcript — we package
    // the whole thing into a single segment with no word timings. They're
    // (Historical run_char_transcribe lambda removed — every backend now
    // either has a token-prob path or uses the explicit text-only fallback
    // block at the bottom of this function. See PLAN #65.)

#ifdef CA_HAVE_CANARY
    if (s->backend == "canary" && s->canary_ctx) {
        // Canary supports source/target language + punctuation explicitly.
        // Resolution order (most specific wins): per-call `language` arg
        // → sticky `s->source_language` / `s->target_language` → historical
        // default of en→en. Same for punctuation: sticky `s->punctuation`
        // (default true).
        const std::string src = lang_set ? lang : (!s->source_language.empty() ? s->source_language : "en");
        const std::string tgt = !s->target_language.empty() ? s->target_language : src;
        if (s->beam_size_explicit)
            canary_set_beam_size(s->canary_ctx, s->beam_size);
        canary_set_max_new_tokens(s->canary_ctx, s->max_new_tokens); // #292
        // Same routing as the CLI adapter: canary_transcribe_streamed follows
        // the canary-1b-v2 dynamic-chunking blueprint and single-passes any
        // audio that fits one 40 s chunk, so short-audio behavior is
        // unchanged while long audio no longer runs past the trained window.
        canary_result* cr = canary_transcribe_streamed(s->canary_ctx, pcm, n_samples, src.c_str(), tgt.c_str(),
                                                       s->punctuation, 0, 0, -1);
        if (!cr) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = cr->text ? cr->text : "";
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);

        std::vector<ca_token_record> toks;
        toks.reserve((size_t)cr->n_tokens);
        for (int i = 0; i < cr->n_tokens; i++) {
            ca_token_record tk;
            tk.text = cr->tokens[i].text; // already ▁→' ' decoded
            tk.t0 = cr->tokens[i].t0;
            tk.t1 = cr->tokens[i].t1;
            tk.p = cr->tokens[i].p;
            toks.push_back(std::move(tk));
        }
        _fire_token_callbacks(s, toks);
        seg.words = emit_words_from_tokens(toks);
        seg.tokens = std::move(toks);
        canary_result_free(cr);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_CANARY_QWEN
    if (s->backend == "canary-qwen" && s->canary_qwen_ctx) {
        if (s->beam_size_explicit)
            canary_qwen_set_beam_size(s->canary_qwen_ctx, s->beam_size);
        canary_qwen_set_max_new_tokens(s->canary_qwen_ctx, s->max_new_tokens); // #292
        canary_qwen_result* cqr = canary_qwen_transcribe_ex(s->canary_qwen_ctx, pcm, n_samples);
        if (!cqr) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = core_ngram::fix_loops(cqr->text ? cqr->text : "");
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        // #218: keep the tokens array consistent with the loop-fixed text —
        // drop the same duplicate tokens fix_loops removes (mirrors the CLI
        // adapter's fix_loops_keep_indices path; the inline session ABI
        // previously emitted the un-deduplicated tokens).
        std::vector<std::string> tok_texts;
        tok_texts.reserve((size_t)cqr->n_tokens);
        for (int i = 0; i < cqr->n_tokens; i++)
            tok_texts.push_back(cqr->tokens[i].text ? cqr->tokens[i].text : "");
        const std::vector<int> keep = core_ngram::fix_loops_keep_indices(tok_texts);
        std::vector<ca_token_record> toks;
        toks.reserve(keep.size());
        for (int ki : keep) {
            if (ki < 0 || ki >= cqr->n_tokens)
                continue;
            ca_token_record tk;
            tk.text = cqr->tokens[ki].text;
            tk.t0 = 0;
            tk.t1 = seg.t1;
            tk.p = cqr->tokens[ki].p;
            toks.push_back(std::move(tk));
        }
        _fire_token_callbacks(s, toks);
        seg.words = emit_words_from_tokens(toks);
        seg.tokens = std::move(toks);
        filter_words_by_ngram_collapse(seg.words);
        filter_tokens_by_ngram_collapse(seg.tokens);
        canary_qwen_result_free(cqr);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_INDEX_ECHO
    if (s->backend == "index-echo" && s->index_echo_ctx) {
        if (!index_echo_set_target_lang(s->index_echo_ctx,
                                        s->target_language.empty() ? "en" : s->target_language.c_str())) {
            fprintf(stderr, "index-echo target language must be en, ja or es\n");
            delete r;
            return nullptr;
        }
        index_echo_set_temperature(s->index_echo_ctx, s->temperature, (uint32_t)s->seed);
        index_echo_set_max_new_tokens(s->index_echo_ctx, s->max_new_tokens);
        index_echo_set_ask(s->index_echo_ctx, s->ask.c_str());
        if (lang_set)
            fprintf(stderr, "index-echo: source-language hints are absent from the released prompt; the model infers "
                            "the source language\n");
        auto* result = index_echo_transcribe(s->index_echo_ctx, pcm, n_samples);
        if (!result) {
            delete r;
            return nullptr;
        }
        for (int i = 0; i < result->n_cues; ++i) {
            const auto& cue = result->cues[i];
            crispasr_session_seg segment;
            segment.t0 = (int64_t)std::llround(cue.start_seconds * 100);
            segment.t1 = (int64_t)std::llround(cue.end_seconds * 100);
            segment.text = cue.transcript;
            if (*cue.translation)
                segment.text += std::string("\n") + cue.translation;
            r->segments.push_back(std::move(segment));
        }
        if (result->parse_warnings)
            fprintf(stderr, "index-echo: %d malformed subtitle lines\n", result->parse_warnings);
        index_echo_result_free(result);
        return r;
    }
#endif
#ifdef CA_HAVE_LFM2_AUDIO
    if (s->backend == "lfm2-audio" && s->lfm2_audio_ctx) {
        // Forward language hint or ask prompt; fall back to the session language
        const char* lfm2_prompt = nullptr;
        if (!s->ask.empty())
            lfm2_prompt = s->ask.c_str();
        else if (!source_lang.empty())
            lfm2_prompt = source_lang.c_str();
        char* text = lfm2_audio_transcribe(s->lfm2_audio_ctx, pcm, n_samples, lfm2_prompt, 0);
        if (!text) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = text;
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        free(text);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_LFM3_AUDIO
    if (s->backend == "lfm3-audio" && s->lfm3_audio_ctx) {
        // Mirrors examples/cli/crispasr_backend_lfm3_audio.cpp. System prompt:
        // s->ask (free-form instruction) > per-call / sticky source language ->
        // "Perform ASR in <English name>." > "Perform ASR." (auto/unset: the
        // model infers the language; unknown codes also fall back to it).
        std::string sys;
        if (!s->ask.empty()) {
            sys = s->ask;
        } else {
            const std::string eff_lang = lang_set ? lang : s->source_language;
            char* p = lfm3_audio_asr_prompt(eff_lang.empty() ? nullptr : eff_lang.c_str());
            if (p) {
                sys = p;
                free(p);
            }
        }
        // s->max_new_tokens: 0 = runtime default (1024), same contract (#292).
        char* text = lfm3_audio_transcribe(s->lfm3_audio_ctx, pcm, n_samples, sys.empty() ? nullptr : sys.c_str(),
                                           s->max_new_tokens > 0 ? s->max_new_tokens : 0);
        if (!text) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = text;
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        free(text);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_MINI_OMNI2
    if ((s->backend == "mini-omni2" || s->backend == "mini_omni2" || s->backend == "miniomni2") && s->mini_omni2_ctx) {
        mini_omni2_set_ask(s->mini_omni2_ctx, s->ask.empty() ? nullptr : s->ask.c_str());
        mini_omni2_set_max_new_tokens(s->mini_omni2_ctx, s->max_new_tokens); // #292
        char* text = mini_omni2_transcribe(s->mini_omni2_ctx, pcm, n_samples);
        if (!text) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = text;
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        free(text);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_HIGGS_STT
    if ((s->backend == "higgs-stt" || s->backend == "higgs_stt" || s->backend == "higgs-audio-v3-stt") &&
        s->higgs_ctx) {
        // Whole-file chunked encode + ChatML greedy decode lives in
        // higgs_stt_transcribe(). `set_ask` overrides the user-turn prompt:
        // an explicit `s->ask` (custom task) wins; otherwise a per-call /
        // sticky language injects a "Transcribe the speech in <lang>." hint;
        // empty restores the default. Mirrors the CLI adapter.
        if (!s->ask.empty()) {
            higgs_stt_set_ask(s->higgs_ctx, s->ask.c_str());
        } else {
            const std::string eff_lang = lang_set ? lang : s->source_language;
            if (!eff_lang.empty() && eff_lang != "auto") {
                const std::string instr = "Transcribe the speech in " + ca_iso_to_english_lang(eff_lang) +
                                          ". Output only the spoken words in lowercase with no punctuation.";
                higgs_stt_set_ask(s->higgs_ctx, instr.c_str());
            } else {
                higgs_stt_set_ask(s->higgs_ctx, nullptr);
            }
        }
        higgs_stt_set_max_new_tokens(s->higgs_ctx, s->max_new_tokens); // #292
        char* text = higgs_stt_transcribe(s->higgs_ctx, pcm, n_samples);
        if (!text) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = text;
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        free(text);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_QWEN3
    // mega-asr is handled here too via the qwen3_ctx — it's just
    // qwen3 weights with a merged robustness LoRA. See the matching
    // alias set in crispasr_session_open_explicit.
    if ((s->backend == "qwen3" || s->backend == "mega-asr" || s->backend == "mega_asr" || s->backend == "megaasr" ||
         s->backend == "raon-speech") &&
        s->qwen3_ctx) {
        // qwen3-asr's runtime _transcribe() is a stub. Drive the building
        // blocks the CLI adapter uses (compute_mel → run_encoder → tokenize
        // → embed+splice → kv_init → run_llm_kv prefill → greedy decode).
        // Capture per-step softmax probability via core_greedy_decode.
        // #455 Raon-Speech-9B has its own front end (8 s chunks at 24 kHz,
        // per-chunk mel, EmbeddingAdaptor) and prompt (no system turn).
        const bool raon = qwen3_asr_is_raon_speech(s->qwen3_ctx);
        int N_enc = 0, pdim = 0;
        float* audio_embeds = nullptr;
        if (raon) {
            audio_embeds = qwen3_asr_raon_encode(s->qwen3_ctx, pcm, n_samples, &N_enc, &pdim);
        } else {
            int n_mels = 0, T_mel = 0;
            float* mel = qwen3_asr_compute_mel(s->qwen3_ctx, pcm, n_samples, &n_mels, &T_mel);
            if (mel) {
                audio_embeds = qwen3_asr_run_encoder(s->qwen3_ctx, mel, n_mels, T_mel, &N_enc, &pdim);
                std::free(mel);
            }
        }
        if (!audio_embeds) {
            delete r;
            return nullptr;
        }

        // ChatML prompt: <|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n
        // <|audio_start|><|audio_pad|>×N<|audio_end|>{question}<|im_end|>\n
        // <|im_start|>assistant\n[PREFILL]
        //
        // When `s->ask` is set, inject the question between the audio
        // close token and the user-turn end so the LLM answers it
        // instead of producing a verbatim transcript. Otherwise, when a
        // language is set (per-call or sticky source_language), follow
        // the blueprint contract (qwen_asr _build_text_prompt): append
        // an assistant-turn prefill "language <Name><asr_text>" so the
        // model emits transcript text only and cannot answer "language
        // none" (issue #218 empty-output escape). Mirrors the CLI
        // adapter (crispasr_backend_qwen3.cpp); the legacy system-turn
        // instruction stays behind CRISPASR_QWEN3_SYSPROMPT_LANG=1.
        std::string sys_instruction;
        std::string assistant_prefill;
        if (s->ask.empty()) {
            const std::string eff_lang = lang_set ? lang : s->source_language;
            if (!eff_lang.empty() && eff_lang != "auto") {
                const char* legacy_env = getenv("CRISPASR_QWEN3_SYSPROMPT_LANG");
                if (legacy_env && atoi(legacy_env) != 0)
                    sys_instruction = "Transcribe the speech in " + ca_iso_to_english_lang(eff_lang) + ".";
                else
                    assistant_prefill = "language " + ca_iso_to_english_lang(eff_lang) + "<asr_text>";
            }
        }
        // Like VibeVoice, opt in to using session hotwords as free-form context.
        const char* context_env = getenv("CRISPASR_QWEN3_HOTWORDS_AS_CONTEXT");
        const bool hotwords_as_context = qwen3_system_hotwords && context_env && atoi(context_env) != 0;
        std::string text = core_qwen3_prompt::build(
            N_enc, core_qwen3_prompt::with_system_prefix(qwen3_asr_system_prefix(s->qwen3_ctx), sys_instruction),
            s->ask, assistant_prefill, qwen3_system_hotwords && !hotwords_as_context ? s->hotwords : "",
            hotwords_as_context ? s->hotwords : "");
        if (raon) { // RaonPipeline.stt; --ask replaces the instruction
            const std::string eff_lang = lang_set ? lang : s->source_language;
            static bool warned = false;
            if (!warned && !eff_lang.empty() && eff_lang != "auto") {
                warned = true;
                fprintf(stderr,
                        "crispasr[raon-speech]: no language conditioning (en + ko are automatic); "
                        "language '%s' ignored\n",
                        eff_lang.c_str());
            }
            text = "<|im_start|>user\n<|audio_start|>";
            for (int i = 0; i < N_enc; i++)
                text += "<|audio_pad|>";
            text += "<|audio_end|>";
            text += s->ask.empty() ? std::string("Transcribe the audio into text") : s->ask;
            text += "<|im_end|>\n<|im_start|>assistant\n";
        }

        int n_prompt = 0;
        int32_t* raw_ids = qwen3_asr_tokenize(s->qwen3_ctx, text.c_str(), &n_prompt);
        if (!raw_ids) {
            std::free(audio_embeds);
            delete r;
            return nullptr;
        }
        std::vector<int32_t> ids(raw_ids, raw_ids + n_prompt);
        std::free(raw_ids);

        int n_pad_id = 0;
        int32_t* pad_id_arr = qwen3_asr_tokenize(s->qwen3_ctx, "<|audio_pad|>", &n_pad_id);
        const int audio_pad_id = (pad_id_arr && n_pad_id >= 1) ? pad_id_arr[0] : -1;
        std::free(pad_id_arr);
        if (audio_pad_id < 0) {
            std::free(audio_embeds);
            delete r;
            return nullptr;
        }

        float* text_embeds = qwen3_asr_embed_tokens(s->qwen3_ctx, ids.data(), (int)ids.size());
        if (!text_embeds) {
            std::free(audio_embeds);
            delete r;
            return nullptr;
        }
        int spliced = 0;
        for (size_t i = 0; i < ids.size() && spliced < N_enc; i++) {
            if (ids[i] == audio_pad_id) {
                std::memcpy(text_embeds + i * pdim, audio_embeds + (size_t)spliced * pdim, pdim * sizeof(float));
                spliced++;
            }
        }
        std::free(audio_embeds);

        // Blueprint default max_new_tokens=512; KV sized to prompt + decode
        // budget so unchunked long audio isn't capped at 4096 ctx (mirrors
        // the CLI adapter's dynamic sizing).
        const int q3_max_new = s->max_new_tokens > 0 ? s->max_new_tokens : 512;
        if (!qwen3_asr_kv_init(s->qwen3_ctx, std::max(4096, (int)ids.size() + q3_max_new + 16))) {
            std::free(text_embeds);
            delete r;
            return nullptr;
        }
        qwen3_asr_kv_reset(s->qwen3_ctx);

        int n_t = 0, vocab = 0;
        float* logits = qwen3_asr_run_llm_kv(s->qwen3_ctx, text_embeds, (int)ids.size(), 0, &n_t, &vocab);
        std::free(text_embeds);
        if (!logits) {
            delete r;
            return nullptr;
        }

        int eos_id = -1;
        int n_eos = 0;
        int32_t* eos_arr = qwen3_asr_tokenize(s->qwen3_ctx, "<|im_end|>", &n_eos);
        if (eos_arr && n_eos >= 1)
            eos_id = eos_arr[0];
        std::free(eos_arr);

        const int last_off = (n_t - 1) * vocab;
        const int prompt_len_q3 = (int)ids.size();
        if (raon && eos_id >= 0 && eos_id < vocab)
            logits[last_off + eos_id] = -INFINITY; // Raon disable_eos_on_first_output

        core_greedy_decode::Result dec;
        if (s->beam_size > 1) {
            // PLAN §90: session beam_size → qwen3-asr beam decode.
            auto replay = [](qwen3_asr_context* ctx, const int32_t* toks, int n, int pl) -> float* {
                float* emb = qwen3_asr_embed_tokens(ctx, toks, n);
                if (!emb)
                    return nullptr;
                float* lg = qwen3_asr_run_llm_kv(ctx, emb, n, pl, nullptr, nullptr);
                std::free(emb);
                return lg;
            };
            core_beam_decode::Config bcfg;
            bcfg.max_new_tokens = q3_max_new;
            bcfg.eos_id = eos_id;
            bcfg.vocab_size = vocab;
            bcfg.beam_size = s->beam_size;
            bcfg.prompt_len = prompt_len_q3;
            core_kv_slots::keep_words(bcfg, s->qwen3_ctx, qwen3_asr_kv_tensors);
            auto br = core_beam_decode::run_with_probs(s->qwen3_ctx, logits + last_off, replay, bcfg);
            qwen3_asr_kv_reset(s->qwen3_ctx);
            dec.tokens = std::move(br.tokens);
            dec.probs = std::move(br.probs);
        } else {
            const int first_tok = core_greedy_decode::argmax(logits + last_off, vocab);
            const float first_p =
                core_greedy_decode::softmax_of(logits + last_off, vocab, first_tok, logits[last_off + first_tok]);
            core_greedy_decode::Config dec_cfg;
            dec_cfg.max_new_tokens = q3_max_new;
            dec_cfg.eos_id = eos_id;
            dec_cfg.vocab_size = vocab;
            dec_cfg.frequency_penalty = s->frequency_penalty;
            // s->temperature / s->seed default to 0, so this is a no-op unless the
            // caller actually passed --temperature: Config.temperature <= 0 is the
            // historical argmax path. Without these two lines the backend declared
            // CAP_TEMPERATURE while decoding at a hardcoded 0 -- and declaring the
            // cap is what SUPPRESSED the CLI's "unsupported flag" warning, so the
            // flag was accepted in silence and ignored.
            dec_cfg.temperature = s->temperature;
            dec_cfg.seed = s->seed;
            dec = core_greedy_decode::run_with_probs(s->qwen3_ctx, first_tok, first_p, prompt_len_q3,
                                                     qwen3_asr_embed_tokens, qwen3_asr_run_llm_kv, dec_cfg);
        }
        std::free(logits);

        // Detokenize, filtering out qwen3's metadata wrapper tokens
        // (<|im_start|>, <asr_text>, "language <name>", etc.) the same
        // way the CLI adapter does, and project surviving tokens into
        // ca_token_record for word grouping.
        std::string transcript;
        std::vector<ca_token_record> toks;
        toks.reserve(dec.tokens.size());
        bool capture_language = false;
        for (size_t i = 0; i < dec.tokens.size(); i++) {
            const int32_t id = dec.tokens[i];
            if (id == eos_id)
                break;
            const char* raw_piece = qwen3_asr_token_text(s->qwen3_ctx, id);
            if (!raw_piece || !*raw_piece)
                continue;
            std::string raw = raw_piece;
            // Skip qwen3 special tokens and structured tags.
            if (raw.size() >= 2 && raw[0] == '<' && raw[1] == '|')
                continue;
            if (raw.size() >= 2 && raw[0] == '<' && raw.back() == '>')
                continue;
            if (raw.size() >= 5 && raw[0] == '[' && raw[1] == 'P' && raw[2] == 'A' && raw[3] == 'D')
                continue;
            std::string piece = gpt2_byte_decode(raw);
            if (!raon && piece == "language") {
                capture_language = true;
                continue;
            }
            if (capture_language) {
                capture_language = false; // language name eaten, no transcript contribution
                continue;
            }
            transcript += piece;
            ca_token_record tk;
            tk.text = piece;
            tk.t0 = -1;
            tk.t1 = -1;
            tk.p = (i < dec.probs.size()) ? dec.probs[i] : -1.0f;
            toks.push_back(std::move(tk));
        }
        while (!transcript.empty() && (transcript.front() == ' ' || transcript.front() == '\n'))
            transcript.erase(transcript.begin());

        crispasr_session_seg seg;
        seg.text = core_ngram::fix_loops(transcript);
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        _fire_token_callbacks(s, toks);
        seg.words = emit_words_from_tokens(toks);
        seg.tokens = std::move(toks);
        filter_words_by_ngram_collapse(seg.words);
        filter_tokens_by_ngram_collapse(seg.tokens);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_COHERE_V2
    if (s->backend == "cohere_v2" && s->cohere_v2_ctx) {
        // One language (or "auto": the model detects it but doesn't report it); per-call wins, sticky next.
        // Transcript mode: crispasr_session_set_transcript_mode ("" = the model's default, verbatim).
        const std::string src = lang_set ? lang : s->source_language;
        if (s->beam_size_explicit)
            cohere_v2_set_beam_size(s->cohere_v2_ctx, s->beam_size);
        cohere_v2_set_frequency_penalty(s->cohere_v2_ctx, s->frequency_penalty);
        cohere_v2_result* cr = cohere_v2_transcribe_with_timestamps(
            s->cohere_v2_ctx, pcm, n_samples, src.empty() ? nullptr : src.c_str(),
            s->transcript_mode.empty() ? nullptr : s->transcript_mode.c_str(), s->word_timestamps);
        if (!cr) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = cr->text ? cr->text : "";
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        std::vector<ca_token_record> toks;
        toks.reserve((size_t)cr->n_tokens);
        for (int i = 0; i < cr->n_tokens; i++) {
            ca_token_record tk;
            std::string t = cohere_v2_token_text(s->cohere_v2_ctx, cr->tokens[i]);
            for (size_t pos = 0; (pos = t.find("\xE2\x96\x81", pos)) != std::string::npos;)
                t.replace(pos, 3, " ");
            tk.text = t;
            tk.p = std::exp(cr->token_logprobs[i]); // no native token times (-1)
            toks.push_back(std::move(tk));
        }
        _fire_token_callbacks(s, toks);
        // measured word times from the model's timestamp heads, not estimated from tokens
        for (int i = 0; i < cr->n_words; i++) {
            crispasr_session_seg::word w;
            w.text = cr->words[i].text;
            w.t0 = (int64_t)std::lround(cr->words[i].t0 * 100.0f);
            w.t1 = (int64_t)std::lround(cr->words[i].t1 * 100.0f);
            seg.words.push_back(std::move(w));
        }
        seg.tokens = std::move(toks);
        cohere_v2_result_free(cr);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_COHERE
    if (s->backend == "cohere" && s->cohere_ctx) {
        // Cohere takes a single `lang` (source); per-call wins, sticky next.
        const std::string src = lang_set ? lang : (!s->source_language.empty() ? s->source_language : "en");
        cohere_set_max_new_tokens(s->cohere_ctx, s->max_new_tokens);
        cohere_set_frequency_penalty(s->cohere_ctx, s->frequency_penalty);
        if (s->beam_size_explicit)
            cohere_set_beam_size(s->cohere_ctx, s->beam_size);
        cohere_result* cr = cohere_transcribe_ex(s->cohere_ctx, pcm, n_samples, src.c_str(), 0);
        if (!cr) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = core_ngram::fix_loops(cr->text ? cr->text : "");
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);

        std::vector<ca_token_record> toks;
        toks.reserve((size_t)cr->n_tokens);
        for (int i = 0; i < cr->n_tokens; i++) {
            ca_token_record tk;
            tk.text = cr->tokens[i].text; // already ▁→' ' decoded
            tk.t0 = cr->tokens[i].t0;
            tk.t1 = cr->tokens[i].t1;
            tk.p = cr->tokens[i].p;
            toks.push_back(std::move(tk));
        }
        _fire_token_callbacks(s, toks);
        seg.words = emit_words_from_tokens(toks);
        seg.tokens = std::move(toks);
        filter_words_by_ngram_collapse(seg.words);
        filter_tokens_by_ngram_collapse(seg.tokens);
        cohere_result_free(cr);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_GRANITE
    if ((s->backend == "granite" || s->backend == "granite-4.1" || s->backend == "granite-4.1-plus") &&
        s->granite_ctx) {
        // granite_speech_transcribe is a stub. Drive the building blocks:
        // mel → encoder → projector → tokenize prompt → splice projector
        // output into the audio-pad slots → kv prefill → greedy decode.
        int n_mels = 0, T_mel = 0;
        float* mel = granite_speech_compute_mel(s->granite_ctx, pcm, n_samples, &n_mels, &T_mel);
        if (!mel) {
            delete r;
            return nullptr;
        }
        int N_enc = 0, enc_dim = 0;
        float* enc = granite_speech_run_encoder(s->granite_ctx, mel, n_mels, T_mel, &N_enc, &enc_dim);
        std::free(mel);
        if (!enc) {
            delete r;
            return nullptr;
        }
        int N_proj = 0, proj_dim = 0;
        float* proj = granite_speech_run_projector(s->granite_ctx, enc, N_enc, enc_dim, &N_proj, &proj_dim);
        std::free(enc);
        if (!proj) {
            delete r;
            return nullptr;
        }

        int audio_tok = granite_speech_audio_token_id(s->granite_ctx);
        int eos_tok = granite_speech_eos_token_id(s->granite_ctx);
        // Legacy granite-4.0 fallbacks (mirrors crispasr_backend_granite.cpp).
        if (audio_tok < 0)
            audio_tok = 100352;
        if (eos_tok < 0)
            eos_tok = 100257;

        // granite-3.x uses control-token chat template; granite-4.0 uses
        // "USER: …\n ASSISTANT:". Discriminator: audio_token < 50000 ⇒ v3.
        const bool use_v3_template = (audio_tok < 50000);
        // Language steering (mirrors crispasr_backend_granite.cpp): when a
        // language is set and no explicit ask overrides it, replace the
        // default "transcribe into a written format" instruction with
        // "transcribe into <language>".
        const std::string eff_lang = lang_set ? lang : s->source_language;
        const bool want_lang = s->ask.empty() && !eff_lang.empty() && eff_lang != "auto";
        std::vector<int32_t> prefix_ids, suffix_ids;
        if (use_v3_template) {
            const std::string prefix_str = "<|start_of_role|>user<|end_of_role|>";
            std::string suffix_core;
            if (!s->ask.empty())
                suffix_core = s->ask;
            else if (want_lang)
                suffix_core = "can you transcribe the speech into " + ca_iso_to_english_lang(eff_lang) + "?";
            else
                suffix_core = "can you transcribe the speech into a written format?";
            const std::string suffix_str = suffix_core + "<|end_of_text|>\n"
                                                         "<|start_of_role|>assistant<|end_of_role|>";
            int n = 0;
            int32_t* a = granite_speech_tokenize(s->granite_ctx, prefix_str.c_str(), &n);
            if (a && n > 0) {
                prefix_ids.assign(a, a + n);
                std::free(a);
            } else if (a)
                std::free(a);
            a = granite_speech_tokenize(s->granite_ctx, suffix_str.c_str(), &n);
            if (a && n > 0) {
                suffix_ids.assign(a, a + n);
                std::free(a);
            } else if (a)
                std::free(a);
        } else {
            // granite-4.0-1b legacy hardcoded ids: "USER: " + transcription request.
            using core_granite_prompt::kPrefix4;
            using core_granite_prompt::kSuffix4;
            prefix_ids.assign(kPrefix4, kPrefix4 + (sizeof(kPrefix4) / sizeof(kPrefix4[0])));
            if (!s->ask.empty() || want_lang) {
                const std::string instr =
                    !s->ask.empty() ? s->ask
                                    : "can you transcribe the speech into " + ca_iso_to_english_lang(eff_lang) + "?";
                const std::string suffix4_str = core_granite_prompt::legacy_suffix(instr);
                int n = 0;
                int32_t* a = granite_speech_tokenize(s->granite_ctx, suffix4_str.c_str(), &n);
                if (a && n > 0) {
                    suffix_ids.assign(a, a + n);
                    std::free(a);
                } else if (a)
                    std::free(a);
            } else {
                suffix_ids.assign(kSuffix4, kSuffix4 + (sizeof(kSuffix4) / sizeof(kSuffix4[0])));
            }
        }
        if (prefix_ids.empty() || suffix_ids.empty()) {
            std::free(proj);
            delete r;
            return nullptr;
        }

        const int n_prefix = (int)prefix_ids.size();
        const int n_suffix = (int)suffix_ids.size();
        const int total_prompt = n_prefix + N_proj + n_suffix;
        std::vector<int32_t> prompt_ids;
        prompt_ids.reserve(total_prompt);
        for (int id : prefix_ids)
            prompt_ids.push_back(id);
        for (int i = 0; i < N_proj; i++)
            prompt_ids.push_back(audio_tok);
        for (int id : suffix_ids)
            prompt_ids.push_back(id);

        float* all_embeds = granite_speech_embed_tokens(s->granite_ctx, prompt_ids.data(), total_prompt);
        if (!all_embeds) {
            std::free(proj);
            delete r;
            return nullptr;
        }
        for (int i = 0; i < N_proj; i++)
            std::memcpy(all_embeds + (size_t)(n_prefix + i) * proj_dim, proj + (size_t)i * proj_dim,
                        proj_dim * sizeof(float));
        std::free(proj);

        if (!granite_speech_kv_init(s->granite_ctx, 4096)) {
            std::free(all_embeds);
            delete r;
            return nullptr;
        }
        granite_speech_kv_reset(s->granite_ctx);

        int vocab = 0;
        float* logits = granite_speech_run_llm_kv(s->granite_ctx, all_embeds, total_prompt, 0, nullptr, &vocab);
        std::free(all_embeds);
        if (!logits) {
            delete r;
            return nullptr;
        }
        core_greedy_decode::Result dec;
        if (s->beam_size > 1) {
            // PLAN §90: session beam_size → granite beam decode.
            auto replay = [](granite_speech_context* ctx, const int32_t* toks, int n, int pl) -> float* {
                float* emb = granite_speech_embed_tokens(ctx, toks, n);
                if (!emb)
                    return nullptr;
                float* lg = granite_speech_run_llm_kv(ctx, emb, n, pl, nullptr, nullptr);
                std::free(emb);
                return lg;
            };
            core_beam_decode::Config bcfg;
            bcfg.max_new_tokens = s->max_new_tokens > 0 ? s->max_new_tokens : 200;
            bcfg.eos_id = eos_tok;
            bcfg.vocab_size = vocab;
            bcfg.beam_size = s->beam_size;
            bcfg.prompt_len = total_prompt;
            core_kv_slots::keep_words(bcfg, s->granite_ctx, granite_speech_kv_tensors);
            auto br = core_beam_decode::run_with_probs(s->granite_ctx, logits, replay, bcfg);
            granite_speech_kv_reset(s->granite_ctx);
            dec.tokens = std::move(br.tokens);
            dec.probs = std::move(br.probs);
        } else {
            const int first_tok = core_greedy_decode::argmax(logits, vocab);
            const float first_p = core_greedy_decode::softmax_of(logits, vocab, first_tok, logits[first_tok]);
            core_greedy_decode::Config dec_cfg;
            dec_cfg.max_new_tokens = s->max_new_tokens > 0 ? s->max_new_tokens : 200;
            dec_cfg.eos_id = eos_tok;
            dec_cfg.vocab_size = vocab;
            dec_cfg.frequency_penalty = s->frequency_penalty;
            // s->temperature / s->seed default to 0, so this is a no-op unless the
            // caller actually passed --temperature: Config.temperature <= 0 is the
            // historical argmax path. Without these two lines the backend declared
            // CAP_TEMPERATURE while decoding at a hardcoded 0 -- and declaring the
            // cap is what SUPPRESSED the CLI's "unsupported flag" warning, so the
            // flag was accepted in silence and ignored.
            dec_cfg.temperature = s->temperature;
            dec_cfg.seed = s->seed;
            dec = core_greedy_decode::run_with_probs(s->granite_ctx, first_tok, first_p, total_prompt,
                                                     granite_speech_embed_tokens, granite_speech_run_llm_kv, dec_cfg);
        }
        std::free(logits);

        // Detokenize batch via granite's own merge logic for the segment
        // text. Per-token text comes from gpt2_byte_decode of single ids
        // for the word-grouping pass.
        std::vector<int32_t> text_ids;
        text_ids.reserve(dec.tokens.size());
        for (int32_t id : dec.tokens)
            if (id != eos_tok)
                text_ids.push_back(id);
        char* batch_text = granite_speech_decode_tokens(s->granite_ctx, text_ids.data(), (int)text_ids.size());
        std::string transcript = batch_text ? batch_text : "";
        if (batch_text)
            std::free(batch_text);
        while (!transcript.empty() && (transcript.front() == ' ' || transcript.front() == '\n'))
            transcript.erase(transcript.begin());
        transcript = core_ngram::fix_loops(transcript);

        std::vector<ca_token_record> toks;
        toks.reserve(dec.tokens.size());
        for (size_t i = 0; i < dec.tokens.size(); i++) {
            const int32_t id = dec.tokens[i];
            if (id == eos_tok)
                break;
            const char* raw = granite_speech_token_text(s->granite_ctx, id);
            std::string piece = raw ? gpt2_byte_decode(raw) : "";
            ca_token_record tk;
            tk.text = piece;
            tk.t0 = -1;
            tk.t1 = -1;
            tk.p = (i < dec.probs.size()) ? dec.probs[i] : -1.0f;
            toks.push_back(std::move(tk));
        }

        crispasr_session_seg seg;
        seg.text = transcript;
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        _fire_token_callbacks(s, toks);
        seg.words = emit_words_from_tokens(toks);
        seg.tokens = std::move(toks);
        filter_words_by_ngram_collapse(seg.words);
        filter_tokens_by_ngram_collapse(seg.tokens);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_VOXTRAL
    if (s->backend == "voxtral" && s->voxtral_ctx) {
        delete r; // run_voxtral_family creates its own
        VoxtralFamilyOps<voxtral_context> ops;
        ops.compute_mel = &voxtral_compute_mel;
        ops.run_encoder = &voxtral_run_encoder;
        ops.tokenize = &voxtral_tokenize;
        ops.embed_tokens = &voxtral_embed_tokens;
        ops.kv_init = &voxtral_kv_init;
        ops.kv_reset = &voxtral_kv_reset;
        ops.kv_tensors = &voxtral_kv_tensors;
        ops.run_llm_kv = &voxtral_run_llm_kv;
        ops.token_text = &voxtral_token_text;
        ops.audio_pad_id = 24; // Tekken <audio_pad>
        ops.eos_id = 2;        // Tekken </s>
        const std::string eff_lang = lang_set ? lang : (s->source_language.empty() ? "en" : s->source_language);
        // Decode budget as in the CLI's streamed pipeline, ~8 tokens/s and at
        // least 512, unless set_max_new_tokens_per_second chose others;
        // set_max_new_tokens caps it.
        const int max_new = core_session::compute_piece_max_tokens(
            s->max_new_tokens_per_second > 0.0f ? s->max_new_tokens_per_second : 8.0f,
            s->max_new_tokens_min > 0 ? s->max_new_tokens_min : 512, n_samples, 16000, s->max_new_tokens);
        auto* vr = run_voxtral_family(s->voxtral_ctx, ops, pcm, n_samples, eff_lang, s->ask, s->beam_size,
                                      s->temperature, s->seed, max_new);
        // Fire per-token callbacks from the voxtral result words. A looped
        // result may be decoded again: transcribe_piece fires its callbacks
        // once it keeps it.
        if (vr && !vr->looped)
            _fire_word_callbacks(s, vr);
        return vr;
    }
#endif
#ifdef CA_HAVE_VOXTRAL4B
    if (s->backend == "voxtral4b" && s->voxtral4b_ctx) {
        // Voxtral-Mini-4B-Realtime-2602 uses a streaming-prompt convention
        // (BOS + 38 STREAMING_PAD + audio-injection pre_hook) that's
        // qualitatively different from voxtral-3B's [INST]...[TRANSCRIBE]
        // template. The unified `run_voxtral_family` orchestrator above
        // assumes the 3B template and crashes on arbitrary audio sizes
        // (projector stride-8 misalignment). PLAN #7 phase 1+1.5's streaming
        // implementation has the right prompt convention; route session
        // transcribe through it. Bit-exact match to the CLI batch path,
        // validated via tools/bench_streaming_latency.py --check-batch-equality.
        (void)lang;   // voxtral4b-realtime is en-only via the CLI adapter
        (void)s->ask; // streaming path doesn't take Q&A prompts (yet)
        voxtral4b_stream* vs = voxtral4b_stream_open(s->voxtral4b_ctx, /*step_ms*/ 0, /*length_ms*/ 0);
        if (!vs) {
            delete r;
            return nullptr;
        }
        if (voxtral4b_stream_feed(vs, pcm, n_samples) != 0 || voxtral4b_stream_flush(vs) != 1) {
            voxtral4b_stream_close(vs);
            delete r;
            return nullptr;
        }
        std::vector<char> buf(8192, 0);
        double t0_s = 0.0, t1_s = 0.0;
        int64_t counter = 0;
        voxtral4b_stream_get_text(vs, buf.data(), (int)buf.size(), &t0_s, &t1_s, &counter);
        voxtral4b_stream_close(vs);
        crispasr_session_seg seg;
        seg.text = std::string(buf.data());
        seg.t0 = (int64_t)(t0_s * 100.0);
        seg.t1 = (int64_t)(t1_s * 100.0);
        // No per-token records from the streaming API today; word splitting
        // falls back to whitespace via emit_words_from_tokens(empty).
        seg.words = emit_words_from_tokens({});
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_WAV2VEC2
    if (s->backend == "wav2vec2" && s->wav2vec2_ctx) {
        // Encoder + CTC head → logits → greedy decode with per-emission
        // probabilities. Each non-blank emission is a CTC frame; we group
        // them into words on the SentencePiece "|" (= space) boundary.
        auto logits = wav2vec2_compute_logits(*s->wav2vec2_ctx, pcm, n_samples, s->n_threads);
        if (logits.empty()) {
            delete r;
            return nullptr;
        }
        const int V = (int)s->wav2vec2_ctx->hparams.vocab_size;
        const int T = (int)(logits.size() / (size_t)V);
        // Opt-in raw-logits capture for forced alignment (see
        // crispasr_session_set_return_logits). Raw pre-softmax grid, frame-major
        // [n_frames × n_vocab]; copy so the decode below still consumes `logits`.
        if (s->return_logits) {
            r->logits.assign(logits.begin(), logits.end());
            r->n_logit_vocab = V;
            r->n_logit_frames = T;
        }
        auto emits = (s->beam_size > 1)
                         ? wav2vec2_beam_decode_with_probs(*s->wav2vec2_ctx, logits.data(), T, s->beam_size, 2.3f)
                         : wav2vec2_greedy_decode_with_probs(*s->wav2vec2_ctx, logits.data(), T);
        const float frame_dur_s = wav2vec2_frame_dur(*s->wav2vec2_ctx);

        // Build the transcript text and project emissions into the
        // ca_token_record shape that emit_words_from_tokens consumes.
        std::vector<ca_token_record> toks;
        toks.reserve(emits.size());
        std::string text;
        for (const auto& e : emits) {
            text += e.text;
            ca_token_record tk;
            tk.text = e.text;
            tk.t0 = (int64_t)(e.frame_start * frame_dur_s * 100.0);
            tk.t1 = (int64_t)((e.frame_end + 1) * frame_dur_s * 100.0);
            tk.p = e.prob;
            toks.push_back(std::move(tk));
        }
        // Trim leading/trailing spaces from the assembled transcript.
        auto lo = text.find_first_not_of(' ');
        auto hi = text.find_last_not_of(' ');
        text = (lo == std::string::npos) ? "" : text.substr(lo, hi - lo + 1);

        crispasr_session_seg seg;
        seg.text = text;
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        _fire_token_callbacks(s, toks);
        seg.words = emit_words_from_tokens(toks);
        seg.tokens = std::move(toks);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->backend == "vibevoice" && s->vibevoice_ctx) {
        // vibevoice expects 24 kHz. Resample only if the caller supplied
        // 16 kHz (legacy default); skip if already at 24 kHz via
        // crispasr_session_set_pcm_sample_rate + crispasr_audio_load_at_rate.
        const float* vv_pcm = pcm;
        int vv_n = n_samples;
        std::vector<float> pcm24_buf;
        if (s->pcm_sample_rate != 24000) {
            const int n_out = (int)((double)n_samples * 24000.0 / (double)s->pcm_sample_rate);
            pcm24_buf.resize((size_t)n_out);
            for (int i = 0; i < n_out; ++i) {
                const double pos = (double)i * (double)s->pcm_sample_rate / 24000.0;
                int i0 = (int)pos;
                int i1 = i0 + 1;
                if (i0 < 0)
                    i0 = 0;
                if (i1 >= n_samples)
                    i1 = n_samples - 1;
                const float frac = (float)(pos - (double)i0);
                pcm24_buf[(size_t)i] = pcm[i0] * (1.0f - frac) + pcm[i1] * frac;
            }
            vv_pcm = pcm24_buf.data();
            vv_n = n_out;
        }
        // Session hotwords double as vibevoice's free-form context injection
        // (CLI: --context; here the comma-separated hotword list is spliced
        // into the prompt's "with extra info:" slot, PR #223 / issue #224).
        const char* vv_context = s->hotwords.empty() ? nullptr : s->hotwords.c_str();
        vibevoice_set_frequency_penalty(s->vibevoice_ctx, s->frequency_penalty); // #610
        vibevoice_result* vr = vibevoice_transcribe_with_probs_and_context(s->vibevoice_ctx, vv_pcm, vv_n, vv_context);
        if (!vr || !vr->text) {
            if (vr)
                vibevoice_result_free(vr);
            delete r;
            return nullptr;
        }
        std::vector<ca_token_record> toks;
        toks.reserve((size_t)vr->n_tokens);
        for (int i = 0; i < vr->n_tokens; i++) {
            ca_token_record tk;
            const char* raw = vibevoice_token_text(s->vibevoice_ctx, vr->token_ids[i]);
            if (raw && *raw) {
                std::string s_raw = raw;
                // Skip Qwen2 special tokens like <|im_end|>; the runtime
                // filter in vibevoice_transcribe_impl strips them from the
                // segment text but the per-token list keeps them with empty
                // text so confidence indices stay aligned with the ids.
                if (!(s_raw.size() >= 4 && s_raw[0] == '<' && s_raw[1] == '|'))
                    tk.text = gpt2_byte_decode(s_raw); // Qwen2 byte-level BPE
            }
            tk.t0 = -1;
            tk.t1 = -1;
            tk.p = vr->token_probs[i];
            toks.push_back(std::move(tk));
        }
        _fire_token_callbacks(s, toks);
        const std::string raw_text = vr->text;
        const int64_t dur_cs = (int64_t)((double)n_samples * 100.0 / 16000.0);

        // #300: same parse as the CLI adapter — the model answers with a
        // Start/End/Speaker/Content array, so split it into one segment per
        // utterance with the speaker in the structured field. Mirrored here
        // because this ABI reimplements transcribe inline; a fix that landed
        // only in crispasr_backend_vibevoice.cpp would leave every binding
        // handing its callers the raw JSON blob.
        // CRISPASR_VIBEVOICE_RAW_TRANSCRIPT=1 keeps the pre-#300 single segment.
        bool parsed = false;
        if (!crispasr_env::truthy("CRISPASR_VIBEVOICE_RAW_TRANSCRIPT")) {
            const std::vector<core_vibevoice::Utterance> utts = core_vibevoice::parse(raw_text);
            // Split the per-token confidence list the same way as the text, so
            // segment i's words are segment i's tokens and none of the JSON
            // scaffolding.
            std::vector<std::string> tok_texts;
            tok_texts.reserve(toks.size());
            for (const auto& t : toks)
                tok_texts.push_back(t.text);
            const std::vector<std::vector<int>> tok_of = core_vibevoice::assign_tokens(utts, tok_texts);
            // The blob parsed as a transcript. Recorded BEFORE the filter so a
            // response carrying only non-speech markers reports "no speech"
            // rather than falling through to the raw JSON blob (#369). An
            // answer cut off before any Content is a transcript too: its raw
            // JSON is never segment text (#610).
            parsed = !utts.empty() || core_vibevoice::looks_like_transcript(raw_text);
            for (size_t u = 0; u < utts.size(); u++) {
                if (core_vibevoice::is_non_speech_marker(utts[u].text))
                    continue;
                std::string t = utts[u].text;
                while (!t.empty() && (unsigned char)t.front() <= ' ')
                    t.erase(t.begin());
                while (!t.empty() && (unsigned char)t.back() <= ' ')
                    t.pop_back();
                if (t.empty())
                    continue;
                crispasr_session_seg seg;
                seg.text = std::move(t);
                auto clamp_cs = [&](double sec, int64_t fallback) -> int64_t {
                    if (sec < 0.0)
                        return fallback;
                    int64_t cs = (int64_t)(sec * 100.0 + 0.5);
                    if (cs < 0)
                        cs = 0;
                    if (cs > dur_cs)
                        cs = dur_cs;
                    return cs;
                };
                seg.t0 = clamp_cs(utts[u].start_s, 0);
                seg.t1 = clamp_cs(utts[u].end_s, dur_cs);
                if (seg.t1 < seg.t0)
                    seg.t1 = seg.t0;
                if (utts[u].speaker >= 0) {
                    char spk[32];
                    snprintf(spk, sizeof(spk), "(Speaker %d) ", utts[u].speaker);
                    seg.speaker = spk;
                }
                std::vector<ca_token_record> seg_toks;
                seg_toks.reserve(tok_of[u].size());
                for (int idx : tok_of[u])
                    seg_toks.push_back(toks[(size_t)idx]);
                // Same loop collapse as the Content text (#610).
                filter_tokens_by_ngram_collapse(seg_toks);
                seg.words = emit_words_from_tokens(seg_toks);
                seg.tokens = std::move(seg_toks);
                r->segments.push_back(std::move(seg));
            }
        }
        if (!parsed) {
            crispasr_session_seg seg;
            seg.text = raw_text;
            seg.t0 = 0;
            seg.t1 = dur_cs;
            seg.words = emit_words_from_tokens(toks);
            seg.tokens = std::move(toks);
            r->segments.push_back(std::move(seg));
        }
        vibevoice_result_free(vr);
        return r;
    }
#endif
#ifdef CA_HAVE_CTC
    if ((s->backend == "fastconformer-ctc" || s->backend == "canary-ctc") && s->ctc_ctx) {
        float* logits = nullptr;
        int T_enc = 0, V = 0;
        if (canary_ctc_compute_logits(s->ctc_ctx, pcm, n_samples, &logits, &T_enc, &V) != 0 || !logits) {
            delete r;
            return nullptr;
        }
        canary_ctc_decode_result* dr = canary_ctc_greedy_decode_with_probs(s->ctc_ctx, logits, T_enc, V);
        // Opt-in logits capture for forced alignment (see
        // crispasr_session_set_return_logits). canary_ctc_compute_logits returns
        // per-frame log-probabilities (already log-softmaxed), frame-major
        // [n_frames × n_vocab]; copy before the buffer is freed below.
        if (s->return_logits) {
            r->logits.assign(logits, logits + (size_t)T_enc * V);
            r->n_logit_vocab = V;
            r->n_logit_frames = T_enc;
        }
        std::free(logits);
        if (!dr || !dr->text) {
            if (dr)
                canary_ctc_decode_result_free(dr);
            delete r;
            return nullptr;
        }
        const int frame_dur_cs = canary_ctc_frame_dur_cs(s->ctc_ctx);
        crispasr_session_seg seg;
        seg.text = dr->text;
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);

        std::vector<ca_token_record> toks;
        toks.reserve((size_t)dr->n_tokens);
        for (int i = 0; i < dr->n_tokens; i++) {
            ca_token_record tk;
            if (dr->text_lengths[i] > 0)
                tk.text.assign(dr->text + dr->text_offsets[i], (size_t)dr->text_lengths[i]);
            tk.t0 = (int64_t)dr->frame_starts[i] * frame_dur_cs;
            tk.t1 = (int64_t)(dr->frame_ends[i] + 1) * frame_dur_cs;
            tk.p = dr->token_probs[i];
            toks.push_back(std::move(tk));
        }
        _fire_token_callbacks(s, toks);
        seg.words = emit_words_from_tokens(toks);
        seg.tokens = std::move(toks);
        canary_ctc_decode_result_free(dr);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif

    // Helper: package a text-only result with the standard segment span.
    auto package_text_only = [&](char* text, bool need_free) -> crispasr_session_result* {
        if (!text) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = text;
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        r->segments.push_back(std::move(seg));
        if (need_free)
            std::free(text);
        return r;
    };

    // Helper: package a text + per-token result. Constructs ca_token_record
    // entries from typed token arrays and runs the SentencePiece word grouping.
    auto package_with_tokens = [&](char* text, std::vector<ca_token_record>&& toks) -> crispasr_session_result* {
        if (!text) {
            delete r;
            return nullptr;
        }
        crispasr_session_seg seg;
        seg.text = text;
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        _fire_token_callbacks(s, toks);
        seg.words = emit_words_from_tokens(toks);
        seg.tokens = std::move(toks);
        r->segments.push_back(std::move(seg));
        return r;
    };

#ifdef CA_HAVE_GLMASR
    if ((s->backend == "glm-asr" || s->backend == "glmasr" || s->backend == "glm" || s->backend == "glm_asr") &&
        s->glmasr_ctx) {
        // PLAN §90: session beam_size → glm-asr's per-context setter.
        if (s->beam_size_explicit) {
            glm_asr_set_beam_size((glm_asr_context*)s->glmasr_ctx, s->beam_size);
        }
        // ask > language instruction > default (mirrors crispasr_backend_glm_asr.cpp).
        // "en"/"auto" keep the blueprint default transcription prompt —
        // English is its default behaviour; only explicit non-English hints
        // inject an instruction.
        if (!s->ask.empty()) {
            glm_asr_set_ask((glm_asr_context*)s->glmasr_ctx, s->ask.c_str());
        } else {
            const std::string eff_lang = lang_set ? lang : s->source_language;
            if (!eff_lang.empty() && eff_lang != "auto" && eff_lang != "en") {
                const std::string instr = "Please transcribe in " + ca_iso_to_english_lang(eff_lang) + ".";
                glm_asr_set_ask((glm_asr_context*)s->glmasr_ctx, instr.c_str());
            } else {
                glm_asr_set_ask((glm_asr_context*)s->glmasr_ctx, nullptr);
            }
        }
        glm_asr_set_max_new_tokens((glm_asr_context*)s->glmasr_ctx, s->max_new_tokens); // #292
        glm_asr_result* gr = glm_asr_transcribe_with_probs((glm_asr_context*)s->glmasr_ctx, pcm, n_samples);
        if (!gr || !gr->text) {
            if (gr)
                glm_asr_result_free(gr);
            delete r;
            return nullptr;
        }
        std::vector<ca_token_record> toks;
        toks.reserve((size_t)gr->n_tokens);
        for (int i = 0; i < gr->n_tokens; i++) {
            ca_token_record tk;
            // GLM uses GPT-2 byte-level BPE — full table decode (CJK, etc.).
            const char* raw = glm_asr_token_text((glm_asr_context*)s->glmasr_ctx, gr->token_ids[i]);
            if (raw)
                tk.text = gpt2_byte_decode(raw);
            tk.t0 = -1;
            tk.t1 = -1;
            tk.p = gr->token_probs[i];
            toks.push_back(std::move(tk));
        }
        std::string fixed_text = core_ngram::fix_loops(gr->text);
        glm_asr_result_free(gr);

        // issue #218 follow-up: don't route through package_with_tokens()
        // here (shared with kyutai-stt/firered-asr, which aren't affected) —
        // build the segment directly so seg.words can be filtered with the
        // same collapse decision as seg.text, instead of just cleaning the
        // flat text and leaving every repeated word in word-level output.
        crispasr_session_seg seg;
        seg.text = fixed_text;
        seg.t0 = 0;
        seg.t1 = (int64_t)((double)n_samples * 100.0 / 16000.0);
        _fire_token_callbacks(s, toks);
        seg.words = emit_words_from_tokens(toks);
        seg.tokens = std::move(toks);
        filter_words_by_ngram_collapse(seg.words);
        filter_tokens_by_ngram_collapse(seg.tokens);
        r->segments.push_back(std::move(seg));
        return r;
    }
#endif
#ifdef CA_HAVE_KYUTAI
    if ((s->backend == "kyutai-stt" || s->backend == "kyutai" || s->backend == "moshi-stt" ||
         s->backend == "kyutai-stt-2.6b") &&
        s->kyutai_ctx) {
        // PLAN §90: forward sticky session beam_size into kyutai-stt's
        // per-context setter so session-API consumers (CrisperWeaver's
        // worker pool, Rust/Node bindings) get the same beam search
        // the CLI does. 1 = greedy = no-op at the backend level.
        if (s->beam_size_explicit) {
            kyutai_stt_set_beam_size((kyutai_stt_context*)s->kyutai_ctx, s->beam_size);
        }
        // Forward the caller's PCM rate so kyutai skips 16k→24k resample
        // when the audio was already loaded at 24 kHz (issue #263).
        kyutai_stt_set_input_sample_rate((kyutai_stt_context*)s->kyutai_ctx, s->pcm_sample_rate);
        kyutai_stt_result* kr = kyutai_stt_transcribe_with_probs((kyutai_stt_context*)s->kyutai_ctx, pcm, n_samples);
        if (!kr || !kr->text) {
            if (kr)
                kyutai_stt_result_free(kr);
            delete r;
            return nullptr;
        }
        std::vector<ca_token_record> toks;
        toks.reserve((size_t)kr->n_tokens);
        for (int i = 0; i < kr->n_tokens; i++) {
            ca_token_record tk;
            const char* piece = kyutai_stt_token_text((kyutai_stt_context*)s->kyutai_ctx, kr->token_ids[i]);
            if (piece) {
                std::string p = piece;
                for (size_t ci = 0; ci < p.size(); ci++) {
                    if ((unsigned char)p[ci] == 0xE2 && ci + 2 < p.size() && (unsigned char)p[ci + 1] == 0x96 &&
                        (unsigned char)p[ci + 2] == 0x81) {
                        tk.text += ' ';
                        ci += 2;
                    } else {
                        tk.text += p[ci];
                    }
                }
            }
            tk.t0 = -1;
            tk.t1 = -1;
            tk.p = kr->token_probs[i];
            toks.push_back(std::move(tk));
        }
        char* text = strdup(kr->text);
        kyutai_stt_result_free(kr);
        return package_with_tokens(text, std::move(toks));
    }
#endif
#ifdef CA_HAVE_FIRERED
    if ((s->backend == "firered-asr" || s->backend == "firered") && s->firered_ctx) {
        // PLAN §90: session beam_size → firered's per-context setter.
        if (s->beam_size_explicit) {
            firered_asr_set_beam_size((firered_asr_context*)s->firered_ctx, s->beam_size);
        }
        auto* ctx = (firered_asr_context*)s->firered_ctx;
        firered_asr_result* fr =
            s->return_logits ? firered_asr_transcribe_with_ctc_logits(ctx, pcm, n_samples, r->logits, r->n_logit_vocab)
                             : firered_asr_transcribe_with_probs(ctx, pcm, n_samples);
        if (!fr) {
            delete r;
            return nullptr;
        }
        if (r->n_logit_vocab > 0)
            r->n_logit_frames = (int)(r->logits.size() / (size_t)r->n_logit_vocab);
        if (!fr->text) {
            firered_asr_result_free(fr);
            return r;
        }
        std::vector<ca_token_record> toks;
        toks.reserve((size_t)fr->n_tokens);
        for (int i = 0; i < fr->n_tokens; i++) {
            ca_token_record tk;
            const char* piece = firered_asr_token_text(ctx, fr->token_ids[i]);
            if (piece) {
                std::string p = piece;
                for (size_t ci = 0; ci < p.size(); ci++) {
                    if ((unsigned char)p[ci] == 0xE2 && ci + 2 < p.size() && (unsigned char)p[ci + 1] == 0x96 &&
                        (unsigned char)p[ci + 2] == 0x81) {
                        tk.text += ' ';
                        ci += 2;
                    } else {
                        tk.text += p[ci];
                    }
                }
            }
            tk.t0 = -1;
            tk.t1 = -1;
            tk.p = fr->token_probs[i];
            toks.push_back(std::move(tk));
        }
        auto* result = package_with_tokens(fr->text, std::move(toks));
        firered_asr_result_free(fr);
        return result;
    }
#endif
#ifdef CA_HAVE_HIKARI
    if (s->backend == "hikari" && s->hikari_ctx) {
        // Target language = set_target_language; empty / "en" = English ASR.
        // The model decides once per 80 ms; token times are emission times.
        const std::string& tl = s->target_language;
        const bool tr = !tl.empty() && tl != "en";
        if (hikari_set_task(s->hikari_ctx, tr ? 1 : 0, tl.c_str()) != 0) {
            delete r;
            return nullptr;
        }
        if (s->hikari_vad) {
            float z = 0.0f;
            whisper_vad_detect_speech(s->hikari_vad, &z, 0); // fresh Silero state per call
        }
        char* text = hikari_transcribe(s->hikari_ctx, pcm, n_samples);
        if (!text) {
            delete r;
            return nullptr;
        }
        std::vector<ca_token_record> toks;
        for (int i = 0; i < hikari_stream_n_steps(s->hikari_ctx); i++) {
            char* piece = hikari_token_text(s->hikari_ctx, hikari_stream_step_token(s->hikari_ctx, i));
            if (piece && piece[0]) {
                ca_token_record tk;
                tk.text = piece;
                tk.p = 1.0f; // Hikari exposes emission times, not token probabilities.
                tk.t0 = tk.t1 = (int64_t)(hikari_stream_step_time(s->hikari_ctx, i) * 100.0 + 0.5);
                toks.push_back(std::move(tk));
            }
            free(piece);
        }
        // strip the leading space of the first word
        char* lead = text;
        while (*lead == ' ')
            lead++;
        char* out = strdup(lead);
        free(text);
        return package_with_tokens(out, std::move(toks));
    }
#endif
#ifdef CA_HAVE_MOONSHINE
    if (s->backend == "moonshine" && s->moonshine_ctx) {
        // PLAN §90: session beam_size → moonshine's per-context setter.
        if (s->beam_size_explicit) {
            moonshine_set_beam_size((moonshine_context*)s->moonshine_ctx, s->beam_size);
        }
        // #292: forward the session's max_new_tokens (0 keeps the 194 default).
        moonshine_set_max_new_tokens((moonshine_context*)s->moonshine_ctx, s->max_new_tokens);
        moonshine_result* mr = moonshine_transcribe_with_probs((moonshine_context*)s->moonshine_ctx, pcm, n_samples);
        if (!mr || !mr->text) {
            if (mr)
                moonshine_result_free(mr);
            delete r;
            return nullptr;
        }
        std::vector<ca_token_record> toks;
        toks.reserve((size_t)mr->n_tokens);
        for (int i = 0; i < mr->n_tokens; i++) {
            ca_token_record tk;
            const char* piece = moonshine_token_text((moonshine_context*)s->moonshine_ctx, mr->token_ids[i]);
            if (piece && piece[0])
                tk.text = piece;
            tk.t0 = -1;
            tk.t1 = -1;
            tk.p = mr->token_probs[i];
            toks.push_back(std::move(tk));
        }
        char* text = strdup(mr->text);
        moonshine_result_free(mr);
        return package_with_tokens(text, std::move(toks));
    }
#endif
#ifdef CA_HAVE_OMNIASR
    if ((s->backend.rfind("omniasr", 0) == 0) && s->omniasr_ctx) {
        // PLAN §90: session beam_size → omniasr's per-context setter.
        // Effective only on the LLM variant (CTC has no beam path);
        // the CTC fall-through below silently ignores the setting.
        if (s->beam_size_explicit) {
            omniasr_set_beam_size((omniasr_context*)s->omniasr_ctx, s->beam_size);
        }
        omniasr_set_language((omniasr_context*)s->omniasr_ctx, source_lang.c_str());
        // LLM variant produces per-token probs; CTC variant returns nullptr
        // here — fall through to the plain-text path below.
        omniasr_result* oar = omniasr_transcribe_with_probs((omniasr_context*)s->omniasr_ctx, pcm, n_samples);
        if (oar && oar->text) {
            std::vector<ca_token_record> toks;
            toks.reserve((size_t)oar->n_tokens);
            for (int i = 0; i < oar->n_tokens; i++) {
                ca_token_record tk;
                const char* piece = omniasr_token_text((omniasr_context*)s->omniasr_ctx, oar->token_ids[i]);
                if (piece) {
                    std::string p = piece;
                    for (size_t ci = 0; ci < p.size(); ci++) {
                        if ((unsigned char)p[ci] == 0xE2 && ci + 2 < p.size() && (unsigned char)p[ci + 1] == 0x96 &&
                            (unsigned char)p[ci + 2] == 0x81) {
                            tk.text += ' ';
                            ci += 2;
                        } else {
                            tk.text += p[ci];
                        }
                    }
                }
                tk.t0 = -1;
                tk.t1 = -1;
                tk.p = oar->token_probs[i];
                toks.push_back(std::move(tk));
            }
            char* text = strdup(oar->text);
            omniasr_result_free(oar);
            return package_with_tokens(text, std::move(toks));
        }
        if (oar)
            omniasr_result_free(oar);
        // CTC variant: text only (+ optional raw logits for forced alignment).
        if (s->return_logits) {
            float* lg = nullptr;
            int lv = 0, lf = 0;
            char* text =
                omniasr_transcribe_with_logits((omniasr_context*)s->omniasr_ctx, pcm, n_samples, &lg, &lv, &lf);
            crispasr_session_result* res = package_text_only(text, true);
            if (res && lg) {
                res->logits.assign(lg, lg + (size_t)lv * lf);
                res->n_logit_vocab = lv;
                res->n_logit_frames = lf;
            }
            free(lg);
            return res;
        }
        return package_text_only(omniasr_transcribe((omniasr_context*)s->omniasr_ctx, pcm, n_samples), true);
    }
#endif

    // Backends without a token-prob API yet: text-only segment.
    {
        char* text = nullptr;
        bool need_free = true;
#ifdef CA_HAVE_GRANITE_NLE
        if (!text && (s->backend == "granite-4.1-nar" || s->backend == "granite-nle" || s->backend == "granite_nle") &&
            s->granite_nle_ctx) {
            // granite_nle_transcribe is the single high-level entry point —
            // returns malloc'd UTF-8, caller frees. Token-prob accessors
            // aren't exposed on the C-side yet (the LLM editing forward pass
            // doesn't emit per-token p values the same way greedy decoders
            // do), so text-only is the right shape for now.
            text = granite_nle_transcribe(s->granite_nle_ctx, pcm, n_samples);
            need_free = true;
        }
#endif
#ifdef CA_HAVE_FUNASR
        if (!text && s->backend == "funasr" && s->funasr_ctx) {
            if (s->beam_size_explicit)
                funasr_set_beam_size(s->funasr_ctx, s->beam_size);
            funasr_set_language(s->funasr_ctx, source_lang.c_str());
            funasr_set_max_new_tokens(s->funasr_ctx, s->max_new_tokens); // #292
            text = funasr_transcribe(s->funasr_ctx, pcm, n_samples);
            need_free = true;
        }
#endif
#ifdef CA_HAVE_PARAFORMER
        if (!text && s->backend == "paraformer" && s->paraformer_ctx) {
            text = paraformer_transcribe(s->paraformer_ctx, pcm, n_samples);
            need_free = true;
        }
#endif
#ifdef CA_HAVE_ARK_ASR
        if (!text && s->backend == "ark-asr" && s->ark_asr_ctx) {
            // EXPERIMENTAL language steering: ask > -l instruction > promptless.
            if (!s->ask.empty()) {
                ark_asr_set_ask(s->ark_asr_ctx, s->ask.c_str());
            } else {
                const std::string eff_lang = lang_set ? lang : s->source_language;
                if (!eff_lang.empty() && eff_lang != "auto") {
                    const std::string instr = "Transcribe the audio in " + ca_iso_to_english_lang(eff_lang) + ".";
                    ark_asr_set_ask(s->ark_asr_ctx, instr.c_str());
                } else {
                    ark_asr_set_ask(s->ark_asr_ctx, nullptr);
                }
            }
            text = ark_asr_transcribe(s->ark_asr_ctx, pcm, n_samples);
            need_free = true;
        }
#endif
#ifdef CA_HAVE_SENSEVOICE
        if (!text && s->backend == "sensevoice" && s->sensevoice_ctx) {
            if (s->beam_size > 1)
                sensevoice_set_beam_size(s->sensevoice_ctx, s->beam_size, /*gamma=*/2.3f);
            else if (s->beam_size_explicit)
                sensevoice_set_beam_size(s->sensevoice_ctx, 1, /*gamma=*/0.0f);
            text = sensevoice_transcribe(s->sensevoice_ctx, pcm, n_samples,
                                         source_lang.empty() ? nullptr : source_lang.c_str(), /*use_itn=*/true);
            need_free = true;
        }
#endif
#ifdef CA_HAVE_MOONSHINE_STREAMING
#ifdef CRISPASR_HAS_ONNX
        if (!text && s->backend == "moonshine-onnx" && s->moonshine_onnx_ctx) {
            try {
                moonshine_onnx_set_max_new_tokens(s->moonshine_onnx_ctx, s->max_new_tokens);
                auto decoded = moonshine_onnx_transcribe(s->moonshine_onnx_ctx, pcm, n_samples);
                text = strdup(decoded.c_str());
            } catch (const std::exception& e) {
                fprintf(stderr, "crispasr[moonshine-onnx]: %s\n", e.what());
                delete r;
                return nullptr;
            }
        }
#endif
        if (!text && s->backend == "moonshine-streaming" && s->moonshine_streaming_ctx) {
            if (s->beam_size_explicit)
                moonshine_streaming_set_beam_size((moonshine_streaming_context*)s->moonshine_streaming_ctx,
                                                  s->beam_size);
            moonshine_streaming_result* msr = moonshine_streaming_transcribe_with_probs(
                (moonshine_streaming_context*)s->moonshine_streaming_ctx, pcm, n_samples);
            if (msr && msr->text) {
                std::vector<ca_token_record> toks;
                toks.reserve((size_t)msr->n_tokens);
                for (int i = 0; i < msr->n_tokens; i++) {
                    ca_token_record tk;
                    const char* piece = moonshine_streaming_token_text(
                        (moonshine_streaming_context*)s->moonshine_streaming_ctx, msr->token_ids[i]);
                    if (piece && piece[0])
                        tk.text = piece;
                    tk.t0 = -1;
                    tk.t1 = -1;
                    tk.p = msr->token_probs[i];
                    toks.push_back(std::move(tk));
                }
                char* dup = strdup(msr->text);
                moonshine_streaming_result_free(msr);
                return package_with_tokens(dup, std::move(toks));
            }
            if (msr)
                moonshine_streaming_result_free(msr);
        }
#endif
#ifdef CA_HAVE_GEMMA4_E2B
        if (!text && s->backend == "gemma4-e2b" && s->gemma4_e2b_ctx) {
            if (s->beam_size_explicit)
                gemma4_e2b_set_beam_size((gemma4_e2b_context*)s->gemma4_e2b_ctx, s->beam_size);
            gemma4_e2b_set_ask((gemma4_e2b_context*)s->gemma4_e2b_ctx, s->ask.empty() ? nullptr : s->ask.c_str());
            const std::string src = lang_set ? lang : (!s->source_language.empty() ? s->source_language : "");
            const std::string tgt = !s->target_language.empty() ? s->target_language : (s->translate ? "en" : src);
            if (s->translate || (!tgt.empty() && tgt != src)) {
                char* text = gemma4_e2b_transcribe_ex((gemma4_e2b_context*)s->gemma4_e2b_ctx, pcm, n_samples, 1,
                                                      src.c_str(), tgt.c_str());
                if (text) {
                    return package_text_only(text, true);
                }
            } else {
                gemma4_e2b_result* gr =
                    gemma4_e2b_transcribe_with_probs((gemma4_e2b_context*)s->gemma4_e2b_ctx, pcm, n_samples);
                if (gr && gr->text) {
                    std::vector<ca_token_record> toks;
                    toks.reserve((size_t)gr->n_tokens);
                    for (int i = 0; i < gr->n_tokens; i++) {
                        ca_token_record tk;
                        const char* piece =
                            gemma4_e2b_token_text((gemma4_e2b_context*)s->gemma4_e2b_ctx, gr->token_ids[i]);
                        if (piece && piece[0]) {
                            // Gemma uses SentencePiece-style ▁ markers (U+2581).
                            std::string p = piece;
                            for (size_t ci = 0; ci < p.size(); ci++) {
                                if ((unsigned char)p[ci] == 0xE2 && ci + 2 < p.size() &&
                                    (unsigned char)p[ci + 1] == 0x96 && (unsigned char)p[ci + 2] == 0x81) {
                                    tk.text += ' ';
                                    ci += 2;
                                } else {
                                    tk.text += p[ci];
                                }
                            }
                        }
                        tk.t0 = -1;
                        tk.t1 = -1;
                        tk.p = gr->token_probs[i];
                        toks.push_back(std::move(tk));
                    }
                    char* dup = strdup(gr->text);
                    gemma4_e2b_result_free(gr);
                    return package_with_tokens(dup, std::move(toks));
                }
                if (gr)
                    gemma4_e2b_result_free(gr);
            }
        }
#endif
#ifdef CA_HAVE_MIMO_ASR
        if (!text && s->backend == "mimo-asr" && s->mimo_asr_ctx) {
            // mimo_asr returns null + logs to stderr if the tokenizer companion
            // wasn't set via crispasr_session_set_codec_path. We surface a clean
            // "no transcription" rather than hanging.
            // The user instruction and assistant language tag are independent,
            // matching upstream MiMo's asr_sft prompt contract.
            const std::string eff_lang = lang_set ? lang : s->source_language;
            mimo_asr_set_language(s->mimo_asr_ctx, eff_lang.c_str());
            mimo_asr_set_ask(s->mimo_asr_ctx, s->ask.c_str());
            mimo_asr_set_max_new_tokens(s->mimo_asr_ctx, s->max_new_tokens); // #292
            mimo_asr_result* mr = mimo_asr_transcribe_with_probs(s->mimo_asr_ctx, pcm, n_samples);
            if (mr && mr->text) {
                std::vector<ca_token_record> toks;
                toks.reserve((size_t)mr->n_tokens);
                for (int i = 0; i < mr->n_tokens; i++) {
                    ca_token_record tk;
                    // Mimo uses Qwen2 tokenizer (GPT-2 byte-level BPE) — full table decode.
                    const char* piece = mimo_asr_token_text(s->mimo_asr_ctx, mr->token_ids[i]);
                    if (piece)
                        tk.text = gpt2_byte_decode(piece);
                    tk.t0 = -1;
                    tk.t1 = -1;
                    tk.p = mr->token_probs[i];
                    toks.push_back(std::move(tk));
                }
                char* dup = strdup(mr->text);
                mimo_asr_result_free(mr);
                return package_with_tokens(dup, std::move(toks));
            }
            if (mr)
                mimo_asr_result_free(mr);
        }
#endif
#ifdef CA_HAVE_MOSS_AUDIO
        if (!text && s->moss_audio_ctx) {
            // ask > language instruction > default (mirrors crispasr_backend_moss_audio.cpp).
            std::string prompt_buf;
            const char* prompt = "Transcribe this audio.";
            if (!s->ask.empty()) {
                prompt = s->ask.c_str();
            } else {
                const std::string eff_lang = lang_set ? lang : s->source_language;
                if (!eff_lang.empty() && eff_lang != "auto") {
                    prompt_buf = "Transcribe this audio in " + ca_iso_to_english_lang(eff_lang) + ".";
                    prompt = prompt_buf.c_str();
                }
            }
            text = moss_audio_process(s->moss_audio_ctx, pcm, n_samples, prompt);
            need_free = true;
        }
#endif
#ifdef CA_HAVE_HOJO_ASR
        if (!text && s->hojo_asr_ctx) {
            // Promptless: inputs are BOS + speech embeddings only, so there is
            // nowhere to inject an ask/language hint. Both are ignored.
            hojo_asr_set_max_new_tokens(s->hojo_asr_ctx, s->max_new_tokens); // #292
            text = hojo_asr_transcribe(s->hojo_asr_ctx, pcm, n_samples);
            need_free = true;
        }
#endif
#ifdef CA_HAVE_JAIS_ASR
        if (!text && s->jais_asr_ctx) {
            // Language → decision-tag prefill ([EG], [en], ...); unknown → model decides.
            const std::string eff_lang = lang_set ? lang : s->source_language;
            if (!jais_asr_set_language(s->jais_asr_ctx, eff_lang.c_str()))
                jais_asr_set_language(s->jais_asr_ctx, "auto");
            jais_asr_set_max_new_tokens(s->jais_asr_ctx, s->max_new_tokens);
            text = jais_asr_transcribe(s->jais_asr_ctx, pcm, n_samples);
            need_free = true;
        }
#endif
#ifdef CA_HAVE_MOSS_TRANSCRIBE
        if (!text && s->moss_transcribe_ctx) {
            // ASR-only (promptless legacy layout); language/ask hints are ignored.
            moss_transcribe_set_max_new_tokens(s->moss_transcribe_ctx, s->max_new_tokens); // #292
            text = moss_transcribe_transcribe(s->moss_transcribe_ctx, pcm, n_samples);
            need_free = true;
        }
#endif
#ifdef CA_HAVE_DOTS_SCRIBE
        if (!text && s->dots_scribe_ctx) {
            // Fixed prompt and greedy decoding: language, ask and sampling do not apply.
            dots_scribe_set_max_new_tokens(s->dots_scribe_ctx, s->max_new_tokens);
            dots_scribe_result* ds = dots_scribe_transcribe(s->dots_scribe_ctx, pcm, n_samples);
            if (!ds) {
                delete r;
                return nullptr;
            }
            for (int i = 0; i < ds->n_segments; i++) {
                crispasr_session_seg seg;
                seg.text = ds->segments[i].text;
                seg.t0 = ds->segments[i].t0_cs;
                seg.t1 = ds->segments[i].t1_cs;
                seg.speaker = "(Speaker " + std::to_string(ds->segments[i].speaker_id) + ") ";
                r->segments.push_back(std::move(seg));
            }
            dots_scribe_result_free(ds);
            return r;
        }
#endif
#ifdef CA_HAVE_MOSS_DIARIZE
        if (!text && s->moss_diarize_ctx) {
            if (!s->ask.empty()) {
                moss_diarize_set_ask(s->moss_diarize_ctx, s->ask.c_str());
            } else {
                moss_diarize_set_ask(s->moss_diarize_ctx, nullptr);
            }
            // #292: forward the session's max_new_tokens (crispasr_session_set_max_new_tokens).
            // <= 0: the limit follows the length of the recording, as in the CLI adapter.
            // A limit per second is taken from this call's own length: transcribe_piece decodes a looped piece again
            // in halves, and s->max_new_tokens then still holds the whole piece's limit.
            int max_new = s->max_new_tokens;
            if (s->max_new_tokens_per_second > 0.0f)
                max_new = core_session::compute_piece_max_tokens(s->max_new_tokens_per_second, s->max_new_tokens_min,
                                                                 n_samples, 16000, max_new);
            moss_diarize_set_max_new_tokens(s->moss_diarize_ctx, max_new);
            // #564: beam width and sampling, matching the CLI adapter.
            moss_diarize_set_beam_size(s->moss_diarize_ctx, s->beam_size);
            {
                float t = s->temperature;
                if (s->do_sample == 0)
                    t = 0.0f;
                else if (s->do_sample == 1 && !(t > 0.0f))
                    t = 1.0f;
                moss_diarize_set_sampling(s->moss_diarize_ctx, t, s->top_k, s->top_p, s->seed);
            }
            // Language hint not auto-injected — model auto-detects language.
            // Only inject when explicitly set by the caller (not LID-resolved).
            text = moss_diarize_transcribe(s->moss_diarize_ctx, pcm, n_samples);
            r->looped = moss_diarize_last_looped(s->moss_diarize_ctx);
            if (text) {
                const auto native = moss_diarize_parse_output(text);
                if (!native.empty()) {
                    for (const auto& ms : native) {
                        crispasr_session_seg seg;
                        seg.text = ms.text;
                        seg.t0 = ms.t0_cs;
                        seg.t1 = ms.t1_cs;
                        if (ms.speaker_id > 0)
                            seg.speaker = "(Speaker " + std::to_string(ms.speaker_id) + ") ";
                        r->segments.push_back(std::move(seg));
                    }
                    free(text);
                    return r;
                }
            }
            need_free = true;
        }
#endif
        if (text)
            return package_text_only(text, need_free);
    }

    delete r;
    return nullptr;
}

// Back-compat wrapper. Existing 0.4.x consumers called the 3-arg shape;
// now that's a thin forward to `_lang` with a null language hint, which
// reproduces the historical per-backend defaults (usually "en").
CA_EXPORT crispasr_session_result* crispasr_session_transcribe(crispasr_session* s, const float* pcm, int n_samples) {
    return crispasr_session_transcribe_lang(s, pcm, n_samples, nullptr);
}

// ---------------------------------------------------------------------------
// VAD-driven transcription over the session API.
//
// Runs the requested VAD on the PCM buffer, merges short / overlong slices into
// usable chunks, stitches them into a single contiguous buffer with 0.1s
// silence gaps (crispasr-style), calls crispasr_session_transcribe on
// the stitched buffer, and remaps segment + word timestamps from
// stitched-buffer space back to original-audio positions.
//
// The same algorithm the CLI uses (see examples/cli/crispasr_run.cpp) is
// now reachable from every binding via a single call.
//
// An explicit VAD load/detection failure returns nullptr. Successful detection
// with no speech returns an empty result without running ASR. A null/empty model
// path retains direct transcription. Callers should pass sample_rate = 16000
// for all currently-supported backends.
// ---------------------------------------------------------------------------
struct crispasr_vad_abi_opts {
    float threshold;                 // 0.5 typical
    int32_t min_speech_duration_ms;  // 250
    int32_t min_silence_duration_ms; // 100
    int32_t speech_pad_ms;           // 30
    int32_t chunk_seconds;           // 30 (0 = no max-split)
    int32_t n_threads;               // 4
};

// 0.4.9+: language-aware VAD transcribe. Passing a non-empty ISO 639-1
// code forwards it into whichever backend accepts one (whisper / canary /
// cohere / voxtral / voxtral4b). NULL or empty keeps each backend's
// historical default so this function is a strict superset of
// `crispasr_session_transcribe_vad`.
CA_EXPORT crispasr_session_result* crispasr_session_transcribe_vad_lang(crispasr_session* s, const float* pcm,
                                                                        int n_samples, int sample_rate,
                                                                        const char* vad_model_path,
                                                                        const crispasr_vad_abi_opts* opts_or_null,
                                                                        const char* language) {
    if (!s || !pcm || n_samples <= 0 || sample_rate <= 0)
        return nullptr;

    // Fill a library opts struct from the ABI struct, or use defaults.
    crispasr_vad_options opts;
    if (opts_or_null) {
        opts.threshold = opts_or_null->threshold;
        opts.min_speech_duration_ms = opts_or_null->min_speech_duration_ms;
        opts.min_silence_duration_ms = opts_or_null->min_silence_duration_ms;
        opts.speech_pad_ms = opts_or_null->speech_pad_ms;
        opts.chunk_seconds = opts_or_null->chunk_seconds;
        if (opts_or_null->n_threads > 0)
            opts.n_threads = opts_or_null->n_threads;
    }

    // Only an absent model opts out of VAD. An explicit detector failure must
    // not silently bypass the stage; successful silence must not reach ASR.
    if (!vad_model_path || !*vad_model_path)
        return crispasr_session_transcribe_lang(s, pcm, n_samples, language);
    bool vad_failed = false;
    const auto slices = crispasr_compute_vad_slices(pcm, n_samples, sample_rate, vad_model_path, opts, &vad_failed);
    if (vad_failed) {
        fprintf(stderr, "crispasr: VAD model '%s' failed to load or run\n", vad_model_path);
        return nullptr;
    }
    if (slices.empty()) {
        auto* r = new crispasr_session_result;
        r->backend = s->backend;
        return r;
    }

    // One slice ⇒ no stitching needed, but still clip to the speech region
    // so the backend doesn't burn cycles on leading / trailing silence.
    if (slices.size() == 1) {
        const auto& sl = slices.front();
        auto* result = crispasr_session_transcribe_lang(s, pcm + sl.start, sl.end - sl.start, language);
        if (result) {
            for (auto& segment : result->segments)
                shift_segment(segment, sl.t0_cs);
        }
        return result;
    }

    // Multiple slices ⇒ stitch with 0.1s silence gaps, transcribe once,
    // remap timestamps back to original-audio positions.
    auto stitched = crispasr_stitch_vad_slices(pcm, n_samples, sample_rate, slices);
    // §W5: the inner transcribe sees stitched-timeline timestamps, where every
    // gap is a uniform 0.1 s join. Defer the repeat-merge until after the remap
    // below, or it would collapse utterances that are minutes apart.
    struct DeferGuard {
        crispasr_session* s;
        bool prev;
        ~DeferGuard() { s->hygiene_defer_merge = prev; }
    } defer_guard{s, s->hygiene_defer_merge};
    s->hygiene_defer_merge = true;
    crispasr_session_result* r =
        crispasr_session_transcribe_lang(s, stitched.samples.data(), (int)stitched.samples.size(), language);
    if (!r)
        return nullptr;

    for (auto& seg : r->segments) {
        seg.t0 = crispasr_vad_remap_timestamp(stitched.mapping, seg.t0);
        seg.t1 = crispasr_vad_remap_timestamp(stitched.mapping, seg.t1);
        for (auto& w : seg.words) {
            if (w.t0 >= 0)
                w.t0 = crispasr_vad_remap_timestamp(stitched.mapping, w.t0);
            if (w.t1 >= 0)
                w.t1 = crispasr_vad_remap_timestamp(stitched.mapping, w.t1);
        }
        for (auto& t : seg.tokens) {
            if (t.t0 >= 0)
                t.t0 = crispasr_vad_remap_timestamp(stitched.mapping, t.t0);
            if (t.t1 >= 0)
                t.t1 = crispasr_vad_remap_timestamp(stitched.mapping, t.t1);
        }
    }
    // Timestamps are now on the real timeline, so the deferred merge can run
    // against true inter-segment gaps. Cap and filter already ran inline and
    // are idempotent, so re-running the full pass here is safe.
    apply_session_hygiene(r, true);
    return r;
}

// Back-compat wrapper for 0.4.4–0.4.8 consumers. Forwards to the
// language-aware variant with `language = NULL` (historical defaults).
CA_EXPORT crispasr_session_result* crispasr_session_transcribe_vad(crispasr_session* s, const float* pcm, int n_samples,
                                                                   int sample_rate, const char* vad_model_path,
                                                                   const crispasr_vad_abi_opts* opts_or_null) {
    return crispasr_session_transcribe_vad_lang(s, pcm, n_samples, sample_rate, vad_model_path, opts_or_null, nullptr);
}

// ---------------------------------------------------------------------------
// Speaker diarization (shared across all 4 consumers).
//
// Operates on a PCM buffer + a caller-supplied array of segment timings,
// writes a zero-based speaker index into each segment. Four methods:
//   0 Energy    — stereo only, |L| vs |R| per segment
//   1 Xcorr     — stereo only, TDOA via cross-correlation
//   2 VadTurns  — mono-friendly, alternates every >600 ms gap
//   3 Pyannote  — mono-friendly, ML via GGUF pyannote seg model
//
// `right_pcm` may be null when `is_stereo == 0`. `opts->pyannote_model_path`
// must point at a concrete GGUF for the Pyannote method; other methods
// ignore it.
//
// Returns 0 on success, 1 when Pyannote was requested but the model
// failed to load, -1 on invalid arguments. `speaker = -1` in a seg
// means the method had no information to pick a label for that segment.
//
// #395: crispasr_diarize_segments_turns_abi below is the same call plus the
// audio-derived speaker turns, for callers that need to resolve a speaker
// change INSIDE one of their own segments.
// ---------------------------------------------------------------------------
struct crispasr_diarize_seg_abi {
    int64_t t0_cs;
    int64_t t1_cs;
    int32_t speaker; // out: -1 if unassigned
    int32_t _pad;
};

// #395: a speaker turn the METHOD derived from the audio, independent of the
// caller's segment grid. Only FoxNose produces these; the other methods label
// caller segments directly and emit none.
//
// Same centisecond units AND the same absolute timeline as
// crispasr_diarize_seg_abi: the library works buffer-relative, and this ABI
// adds `opts->slice_t0_cs` back on the way out, so a turn can be compared with
// a caller segment without a frame conversion.
struct crispasr_diarize_turn_abi {
    int64_t t0_cs;
    int64_t t1_cs;
    int32_t speaker; // dense, zero-based; never -1
    int32_t _pad;
};

struct crispasr_diarize_opts_abi {
    int32_t method; // 0..5 from crispasr_diarize_method_t
    int32_t n_threads;
    int64_t slice_t0_cs;
    // The model GGUF of the model-based methods: the pyannote segmentation net
    // for method 3, the Nemotron-3-Diarization sortformer GGUF for method 5
    // (#466 - reusing the field keeps the struct, and every binding's
    // hand-written mirror of it, unchanged). Ignored by the other methods.
    const char* pyannote_model_path;
    // #324 FoxNose (method 4). APPEND-ONLY: bindings lay this struct out by
    // hand, so new fields go at the END and EVERY hand-written layout is
    // updated in the same commit:
    //   - bindings/go/crispasr_session.go (cgo preamble)
    //   - crispasr-sys/src/lib.rs (CrispasrDiarizeOptsAbi + layout test)
    //   - flutter/crispasr/lib/src/crispasr.dart (diarizeSegments 48-byte buf)
    // (#332: the Rust and Dart mirrors were missed when #324 appended the
    // FoxNose fields — the C side reads every field unconditionally, so a
    // short caller struct is an out-of-bounds read.)
    const char* foxnose_embedder_path; // required for method 4
    int32_t min_speakers;              // 0 -> 1
    int32_t max_speakers;              // 0 -> 8
    int32_t num_speakers;              // >0 pins the count
    int32_t _pad2;
};

// #332: pin the ABI layout the hand-written binding mirrors replicate byte
// for byte. If an append changes these numbers, every mirror listed above
// must change in the same commit — and each mirror's own layout test
// (crispasr-sys `diarize_abi_layout`, flutter's 48-byte buffer) with it.
//
// The numbers are the 64-bit layout, which is what every binding mirror
// targets — so each assertion is conditioned on a 64-bit pointer. wasm32 has
// 4-byte pointers and a legitimately smaller struct; asserting the 64-bit
// numbers there broke all three Build WASM legs on main.
static constexpr bool k_abi_is_64bit = sizeof(void*) == 8;
static_assert(!k_abi_is_64bit || sizeof(crispasr_diarize_seg_abi) == 24,
              "diarize seg ABI layout changed — update every binding mirror");
static_assert(!k_abi_is_64bit || sizeof(crispasr_diarize_turn_abi) == 24,
              "diarize turn ABI layout changed — update every binding mirror");
static_assert(!k_abi_is_64bit || sizeof(crispasr_diarize_opts_abi) == 48,
              "diarize opts ABI layout changed — update every binding mirror");
static_assert(!k_abi_is_64bit || offsetof(crispasr_diarize_opts_abi, pyannote_model_path) == 16,
              "diarize opts ABI layout drifted");
static_assert(!k_abi_is_64bit || offsetof(crispasr_diarize_opts_abi, foxnose_embedder_path) == 24,
              "diarize opts ABI layout drifted");
static_assert(!k_abi_is_64bit || offsetof(crispasr_diarize_opts_abi, min_speakers) == 32,
              "diarize opts ABI layout drifted");

// #395: the turn-forwarding superset of crispasr_diarize_segments_abi. Both
// entry points share this body; the older one passes no turn buffer and is
// byte-for-byte unchanged in behaviour.
//
// `out_turns` / `n_turns_cap` / `out_n_turns` are all optional:
//   - out_n_turns non-NULL always receives the TOTAL number of turns the
//     method derived, whether or not they fit (so a caller can size and
//     retry — at the cost of a second full pass, since the ABI is stateless).
//   - out_turns non-NULL receives up to n_turns_cap of them.
// Returns 2 when a turn buffer was supplied and could not hold them all; the
// segments are still fully labelled in that case, and the first n_turns_cap
// turns are still written. With out_turns == NULL nothing can be truncated,
// so the count query alone returns 0.
static int diarize_segments_abi_impl(const float* left_pcm, const float* right_pcm, int32_t n_samples,
                                     int32_t is_stereo, crispasr_diarize_seg_abi* segs, int32_t n_segs,
                                     const crispasr_diarize_opts_abi* opts, crispasr_diarize_turn_abi* out_turns,
                                     int32_t n_turns_cap, int32_t* out_n_turns) {
    if (!left_pcm || !segs || n_segs <= 0 || !opts)
        return -1;
    if (opts->method < 0 || opts->method > 5) // 5 = Sortformer (#466)
        return -1;
    if (n_turns_cap < 0)
        return -1;

    CrispasrDiarizeOptions lib_opts;
    lib_opts.method = static_cast<CrispasrDiarizeMethod>(opts->method);
    lib_opts.n_threads = opts->n_threads > 0 ? opts->n_threads : 4;
    lib_opts.slice_t0_cs = opts->slice_t0_cs;
    if (opts->pyannote_model_path) {
        lib_opts.pyannote_model_path = opts->pyannote_model_path;
        lib_opts.sortformer_model_path = opts->pyannote_model_path; // method 5 reads the same field
    }
    if (opts->foxnose_embedder_path)
        lib_opts.foxnose_embedder_path = opts->foxnose_embedder_path;
    lib_opts.min_speakers = opts->min_speakers > 0 ? opts->min_speakers : 1;
    lib_opts.max_speakers = opts->max_speakers > 0 ? opts->max_speakers : 8;
    lib_opts.num_speakers = opts->num_speakers;

    std::vector<CrispasrDiarizeSegment> lib_segs;
    lib_segs.reserve(n_segs);
    for (int i = 0; i < n_segs; i++)
        lib_segs.push_back({segs[i].t0_cs, segs[i].t1_cs, segs[i].speaker});

    const float* r = (is_stereo && right_pcm) ? right_pcm : left_pcm;
    // Only collect turns when someone asked, so the legacy entry point keeps
    // its allocation profile exactly.
    std::vector<CrispasrDiarizeTurn> lib_turns;
    const bool want_turns = (out_turns != nullptr) || (out_n_turns != nullptr);
    const bool ok = crispasr_diarize_segments(left_pcm, r, n_samples, is_stereo != 0, lib_segs, lib_opts,
                                              want_turns ? &lib_turns : nullptr);
    if (!ok)
        return 1;

    for (int i = 0; i < n_segs; i++) {
        segs[i].speaker = lib_segs[i].speaker;
    }

    const int64_t n_turns = (int64_t)lib_turns.size();
    if (out_n_turns)
        *out_n_turns = (int32_t)std::min<int64_t>(n_turns, INT32_MAX);
    if (out_turns) {
        const int64_t n_copy = std::min<int64_t>(n_turns, n_turns_cap);
        for (int64_t i = 0; i < n_copy; i++) {
            const CrispasrDiarizeTurn& t = lib_turns[(size_t)i];
            // Library turns are buffer-relative seconds; segments are absolute
            // centiseconds. Hand back the frame the caller already speaks.
            out_turns[i].t0_cs = opts->slice_t0_cs + (int64_t)std::llround(t.start_s * 100.0);
            out_turns[i].t1_cs = opts->slice_t0_cs + (int64_t)std::llround(t.end_s * 100.0);
            out_turns[i].speaker = t.speaker;
            out_turns[i]._pad = 0;
        }
        if (n_turns > n_turns_cap)
            return 2; // segments are labelled; the turn buffer was short
    }
    return 0;
}

CA_EXPORT int crispasr_diarize_segments_abi(const float* left_pcm, const float* right_pcm, int32_t n_samples,
                                            int32_t is_stereo, crispasr_diarize_seg_abi* segs, int32_t n_segs,
                                            const crispasr_diarize_opts_abi* opts) {
    return diarize_segments_abi_impl(left_pcm, right_pcm, n_samples, is_stereo, segs, n_segs, opts, nullptr, 0,
                                     nullptr);
}

// ---------------------------------------------------------------------------
// #395: diarize AND hand back the audio-derived speaker turns.
//
// Identical to crispasr_diarize_segments_abi in every respect, plus the three
// trailing turn parameters. A caller that passes NULL / 0 / NULL for them gets
// exactly the older function.
//
// Why this exists: labelling alone can never resolve finer than the segment
// grid the caller sent in — a segment straddling a speaker change is silently
// awarded to whoever holds the majority of it. FoxNose derives its own turns
// from the audio and already exposes them on the C++ API; callers with word
// timestamps use them to SPLIT such a segment before labelling.
//
// Only FoxNose (method 4) derives turns. The other methods label the caller's
// segments directly and report 0 turns — not an error.
// ---------------------------------------------------------------------------
CA_EXPORT int crispasr_diarize_segments_turns_abi(const float* left_pcm, const float* right_pcm, int32_t n_samples,
                                                  int32_t is_stereo, crispasr_diarize_seg_abi* segs, int32_t n_segs,
                                                  const crispasr_diarize_opts_abi* opts,
                                                  crispasr_diarize_turn_abi* out_turns, int32_t n_turns_cap,
                                                  int32_t* out_n_turns) {
    return diarize_segments_abi_impl(left_pcm, right_pcm, n_samples, is_stereo, segs, n_segs, opts, out_turns,
                                     n_turns_cap, out_n_turns);
}

// ---------------------------------------------------------------------------
// Language identification (shared across all 4 consumers).
//
// Runs LID on a 16 kHz mono float PCM buffer. Two methods:
//   0 Whisper — encoder + lang head on a multilingual ggml-*.bin
//   1 Silero  — GGUF-packed Silero 95-language classifier
//
// `model_path` must point to a concrete file on disk (callers handle
// auto-download themselves — the CLI has a shim for that; wrappers can
// ship the model as an asset).
//
// Returns 0 on success. `out_lang_buf` is populated with a null-terminated
// ISO-639-1 code (e.g. "en", "de"). `out_confidence` gets the posterior
// probability ([0, 1]) on whisper or silero's softmax peak.
//
// Error codes: -1 = invalid args, 1 = model load / detect failure, 2 =
// output buffer too small.
// ---------------------------------------------------------------------------
CA_EXPORT int crispasr_detect_language_pcm(const float* samples, int32_t n_samples,
                                           int32_t method,         // 0 = whisper, 1 = silero
                                           const char* model_path, // concrete path (required)
                                           int32_t n_threads,
                                           int32_t use_gpu, // 0 / 1
                                           int32_t gpu_device,
                                           int32_t flash_attn, // 0 / 1
                                           char* out_lang_buf, int32_t out_lang_cap, float* out_confidence) {
    if (!samples || n_samples <= 0 || !model_path || !out_lang_buf || out_lang_cap <= 0)
        return -1;
    if (method < 0 || method > 3)
        return -1;

    CrispasrLidOptions opts;
    opts.method = static_cast<CrispasrLidMethod>(method);
    opts.model_path = model_path;
    opts.n_threads = n_threads > 0 ? n_threads : 4;
    opts.use_gpu = use_gpu != 0;
    opts.gpu_device = gpu_device;
    opts.flash_attn = flash_attn != 0;
    opts.verbose = false;

    CrispasrLidResult r;
    if (!crispasr_detect_language(samples, n_samples, opts, r)) {
        crispasr_lid_free_cache(); // free GPU memory even on failure
        return 1;
    }

    // Free cached LID context to release GPU VRAM for subsequent ASR calls
    crispasr_lid_free_cache();

    if ((int)r.lang_code.size() + 1 > out_lang_cap)
        return 2;
    std::memcpy(out_lang_buf, r.lang_code.c_str(), r.lang_code.size());
    out_lang_buf[r.lang_code.size()] = '\0';
    if (out_confidence)
        *out_confidence = r.confidence;
    return 0;
}

// ---------------------------------------------------------------------------
// RNNoise audio enhancement (transcribe pre-step).
//
// Takes a 16 kHz mono float32 PCM buffer in [-1, 1] and writes the
// denoised result into a caller-allocated output buffer of the same
// length. Internally upsamples to 48 kHz, runs RNNoise's 480-sample
// frame loop, and downsamples back. State is allocated and freed per
// call so concurrent worker isolates can invoke this safely.
//
// Returns:
//   *  0 — success; out_pcm populated with denoised samples.
//   * -1 — invalid args (null pointer, n_samples <= 0, out_cap < n_samples).
//   * -2 — RNNoise init / processing failure (resampler init, etc).
// ---------------------------------------------------------------------------
CA_EXPORT int crispasr_enhance_audio_rnnoise(const float* in_pcm, int32_t n_samples, float* out_pcm, int32_t out_cap) {
#if defined(CRISPASR_RNNOISE)
    if (!in_pcm || !out_pcm || n_samples <= 0 || out_cap < n_samples)
        return -1;

    CrispasrEnhanceOptions opts;
    opts.method = CrispasrEnhanceMethod::Rnnoise;
    opts.verbose = false;

    if (!crispasr_enhance_audio(in_pcm, n_samples, out_pcm, opts))
        return -2;
    return 0;
#else
    (void)in_pcm;
    (void)n_samples;
    (void)out_pcm;
    (void)out_cap;
    return -2; // RNNoise not compiled on this platform
#endif
}

// ---------------------------------------------------------------------------
// Text-LID (P13.5 Phase 7 — downstream consumers' text-LID needs).
//
// Wraps the existing internal `text_lid_dispatch.h` façade (CLD3 +
// GlotLID/LID-176 fastText) as a stable C-ABI export so the Rust /
// Dart / Python bindings can drop the CLI-shell-out fallback they
// were using for text language detection.  Mirrors the audio-side
// `crispasr_detect_language_pcm` shape: caller supplies a model
// path + output buffer, function returns an int status code and
// writes the label + confidence via out-params.
//
// Label format depends on the loaded GGUF:
//   * CLD3 backend (lid-cld3 arch) — ISO 639-1 two-letter codes
//     ('en', 'de', 'zh-Latn') across 109 labels.
//   * fastText backend (lid-fasttext arch) — ISO 639-3 + script
//     ('eng_Latn', 'sco_Latn') across 2102 (GlotLID-V3) or 176
//     (LID-176) labels.
// Callers that need ISO 639-1 normalisation must do it on their side;
// the dispatcher intentionally returns the model's native label space
// to preserve information (CLD3's `zh-Latn` and GlotLID's `eng_Latn`
// both carry script tags that a naive 2-letter normalisation would
// drop).
//
// Returns:
//   *  0 — success; out_label_buf + out_confidence populated.
//   * -1 — invalid args (null pointer, n_threads <= 0, out_cap < 1).
//   *  1 — dispatcher init failure (bad GGUF, unsupported architecture).
//   *  2 — output buffer too small for the predicted label.
CA_EXPORT int crispasr_text_detect_language(const char* text, const char* model_path, int32_t n_threads,
                                            char* out_label_buf, int32_t out_label_cap, float* out_confidence) {
    if (!text || !model_path || !out_label_buf || out_label_cap <= 0)
        return -1;
    if (n_threads <= 0)
        n_threads = 1;

    text_lid_context* ctx = text_lid_init_from_file(model_path, n_threads);
    if (!ctx)
        return 1;

    float conf = 0.0f;
    const char* label = text_lid_predict(ctx, text, &conf);
    if (!label) {
        text_lid_free(ctx);
        return 1;
    }

    const size_t label_len = std::strlen(label);
    if (static_cast<int32_t>(label_len) + 1 > out_label_cap) {
        text_lid_free(ctx);
        return 2;
    }

    std::memcpy(out_label_buf, label, label_len);
    out_label_buf[label_len] = '\0';
    if (out_confidence)
        *out_confidence = conf;

    text_lid_free(ctx);
    return 0;
}

// ---------------------------------------------------------------------------
// CTC / forced-aligner word timings (shared across all 4 consumers).
//
// Runs a CTC aligner (canary-ctc by default, qwen3-forced-aligner when
// the filename matches) on a transcript + audio pair and emits one
// per-word entry with centisecond timings. Useful for LLM-based
// backends (qwen3, voxtral, voxtral4b, granite) that don't produce
// per-word timestamps on their own.
//
// Because each aligned word carries a dynamically-sized UTF-8 text
// string, the result is returned as an opaque handle that the caller
// frees with `crispasr_align_result_free`. Accessors below mirror the
// session-result accessor pattern.
// ---------------------------------------------------------------------------
struct crispasr_align_result {
    std::vector<CrispasrAlignedWord> words;
};

struct crispasr_ultra_align_result {
    std::vector<CrispasrUltraAlignedWord> words;
};

CA_EXPORT crispasr_ultra_align_result* crispasr_align_words_ultra_abi(const char* aligner_model, const char* head_model,
                                                                      const char* transcript, const float* samples,
                                                                      int32_t n_samples, int32_t n_threads) {
    if (!aligner_model || !head_model || !transcript || !samples || n_samples <= 0)
        return nullptr;
    try {
        auto result = std::make_unique<crispasr_ultra_align_result>();
        if (!crispasr_align_words_ultra(aligner_model, head_model, transcript, samples, n_samples, n_threads,
                                        result->words))
            return nullptr;
        return result.release();
    } catch (...) {
        return nullptr;
    }
}

CA_EXPORT int crispasr_ultra_align_result_n_words(const crispasr_ultra_align_result* r) {
    return r ? static_cast<int>(r->words.size()) : 0;
}
CA_EXPORT const char* crispasr_ultra_align_result_word_text(const crispasr_ultra_align_result* r, int i) {
    return r && i >= 0 && static_cast<size_t>(i) < r->words.size() ? r->words[i].text.c_str() : "";
}
CA_EXPORT double crispasr_ultra_align_result_word_start_ms(const crispasr_ultra_align_result* r, int i) {
    return r && i >= 0 && static_cast<size_t>(i) < r->words.size() ? r->words[i].start_ms : 0.0;
}
CA_EXPORT double crispasr_ultra_align_result_word_end_ms(const crispasr_ultra_align_result* r, int i) {
    return r && i >= 0 && static_cast<size_t>(i) < r->words.size() ? r->words[i].end_ms : 0.0;
}
CA_EXPORT void crispasr_ultra_align_result_free(crispasr_ultra_align_result* r) {
    delete r;
}

CA_EXPORT crispasr_align_result* crispasr_align_words_abi(const char* aligner_model, const char* transcript,
                                                          const float* samples, int32_t n_samples, int64_t t_offset_cs,
                                                          int32_t n_threads) {
    if (!aligner_model || !transcript || !samples || n_samples <= 0)
        return nullptr;
    auto* r = new crispasr_align_result();
    r->words =
        crispasr_align_words(aligner_model, transcript, samples, n_samples, t_offset_cs, n_threads > 0 ? n_threads : 4);
    if (r->words.empty()) {
        delete r;
        return nullptr;
    }
    return r;
}

CA_EXPORT crispasr_align_result* crispasr_align_words_nemotron_hybrid_f32_abi(const char* original,
                                                                              const char* companion,
                                                                              const char* transcript,
                                                                              const float* samples, int32_t n_samples,
                                                                              int64_t t_offset_cs, int32_t n_threads) {
    if (!original || !companion || !transcript || !samples || n_samples <= 0)
        return nullptr;
    try {
        auto words = crispasr_align_words_nemotron_hybrid_f32(original, companion, transcript, samples, n_samples,
                                                              t_offset_cs, n_threads > 0 ? n_threads : 4);
        if (words.empty())
            return nullptr;
        auto* result = new crispasr_align_result();
        result->words = std::move(words);
        return result;
    } catch (const std::exception&) {
        return nullptr;
    }
}

CA_EXPORT int crispasr_align_result_n_words(crispasr_align_result* r) {
    return r ? (int)r->words.size() : 0;
}

CA_EXPORT const char* crispasr_align_result_word_text(crispasr_align_result* r, int i) {
    return (r && i >= 0 && i < (int)r->words.size()) ? r->words[i].text.c_str() : "";
}

CA_EXPORT int64_t crispasr_align_result_word_t0(crispasr_align_result* r, int i) {
    return (r && i >= 0 && i < (int)r->words.size()) ? r->words[i].t0_cs : 0;
}

CA_EXPORT int64_t crispasr_align_result_word_t1(crispasr_align_result* r, int i) {
    return (r && i >= 0 && i < (int)r->words.size()) ? r->words[i].t1_cs : 0;
}

CA_EXPORT int crispasr_align_result_n_characters(crispasr_align_result* r, int word) {
    return (r && word >= 0 && word < (int)r->words.size()) ? (int)r->words[word].characters.size() : 0;
}
static const CrispasrAlignedCharacter* ca_aligned_character(crispasr_align_result* r, int word, int i) {
    return i >= 0 && i < crispasr_align_result_n_characters(r, word) ? &r->words[word].characters[i] : nullptr;
}
CA_EXPORT const char* crispasr_align_result_character_text(crispasr_align_result* r, int word, int i) {
    const auto* ch = ca_aligned_character(r, word, i);
    return ch ? ch->text.c_str() : "";
}
CA_EXPORT int64_t crispasr_align_result_character_t0(crispasr_align_result* r, int word, int i) {
    const auto* ch = ca_aligned_character(r, word, i);
    return ch ? ch->t0_cs : 0;
}
CA_EXPORT int64_t crispasr_align_result_character_t1(crispasr_align_result* r, int word, int i) {
    const auto* ch = ca_aligned_character(r, word, i);
    return ch ? ch->t1_cs : 0;
}

CA_EXPORT void crispasr_align_result_free(crispasr_align_result* r) {
    if (r)
        delete r;
}

// ---------------------------------------------------------------------------
// HF download + filesystem cache (shared across all 4 consumers).
//
// Writes the resolved path into `out_buf` (null-terminated) and returns 0
// on success. Returns -1 on invalid args, 1 on download failure, 2 when
// the output buffer is too small to hold the resolved path.
//
// `cache_dir_override` may be nullptr / empty to use the platform default
// (~/.cache/crispasr on POSIX, %USERPROFILE%/.cache/crispasr on Windows).
// ---------------------------------------------------------------------------
CA_EXPORT int crispasr_cache_ensure_file_abi(const char* filename, const char* url, int32_t quiet,
                                             const char* cache_dir_override, char* out_buf, int32_t out_cap) {
    if (!filename || !url || !out_buf || out_cap <= 0)
        return -1;
    const std::string override_s = cache_dir_override ? cache_dir_override : "";
    const std::string path = crispasr_cache::ensure_cached_file(filename, url, quiet != 0, "crispasr", override_s);
    if (path.empty())
        return 1;
    if ((int)path.size() + 1 > out_cap)
        return 2;
    std::memcpy(out_buf, path.c_str(), path.size());
    out_buf[path.size()] = '\0';
    return 0;
}

// Write the resolved cache dir (creating it if missing) into `out_buf`.
// Same return convention as above.
CA_EXPORT int crispasr_cache_dir_abi(const char* cache_dir_override, char* out_buf, int32_t out_cap) {
    if (!out_buf || out_cap <= 0)
        return -1;
    const std::string override_s = cache_dir_override ? cache_dir_override : "";
    const std::string d = crispasr_cache::dir(override_s);
    if (d.empty())
        return 1;
    if ((int)d.size() + 1 > out_cap)
        return 2;
    std::memcpy(out_buf, d.c_str(), d.size());
    out_buf[d.size()] = '\0';
    return 0;
}

// ---------------------------------------------------------------------------
// Known-model registry lookup.
//
// Writes the canonical filename, HF URL, and human-readable approx size
// into caller-provided buffers. Returns 0 on hit, 1 on miss, -1 on
// invalid args, 2 when any of the output buffers is too small.
// ---------------------------------------------------------------------------
static int write_entry(const CrispasrRegistryEntry& e, char* out_filename, int32_t filename_cap, char* out_url,
                       int32_t url_cap, char* out_size, int32_t size_cap) {
    if ((int)e.filename.size() + 1 > filename_cap || (int)e.url.size() + 1 > url_cap ||
        (int)e.approx_size.size() + 1 > size_cap)
        return 2;
    std::memcpy(out_filename, e.filename.c_str(), e.filename.size());
    out_filename[e.filename.size()] = '\0';
    std::memcpy(out_url, e.url.c_str(), e.url.size());
    out_url[e.url.size()] = '\0';
    std::memcpy(out_size, e.approx_size.c_str(), e.approx_size.size());
    out_size[e.approx_size.size()] = '\0';
    return 0;
}

CA_EXPORT int crispasr_registry_lookup_abi(const char* backend, char* out_filename, int32_t filename_cap, char* out_url,
                                           int32_t url_cap, char* out_size, int32_t size_cap) {
    if (!backend || !out_filename || !out_url || !out_size || filename_cap <= 0 || url_cap <= 0 || size_cap <= 0)
        return -1;
    CrispasrRegistryEntry e;
    if (!crispasr_registry_lookup(backend, e))
        return 1;
    return write_entry(e, out_filename, filename_cap, out_url, url_cap, out_size, size_cap);
}

CA_EXPORT int crispasr_registry_lookup_by_filename_abi(const char* filename, char* out_filename, int32_t filename_cap,
                                                       char* out_url, int32_t url_cap, char* out_size,
                                                       int32_t size_cap) {
    if (!filename || !out_filename || !out_url || !out_size || filename_cap <= 0 || url_cap <= 0 || size_cap <= 0)
        return -1;
    CrispasrRegistryEntry e;
    if (!crispasr_registry_lookup_by_filename(filename, e))
        return 1;
    return write_entry(e, out_filename, filename_cap, out_url, url_cap, out_size, size_cap);
}

// Write a comma-separated list of every backend name in the registry to
// `out_csv`. Returns the number of bytes written (excluding NUL) on
// success, or a negative error. Wrappers iterate the CSV then call
// crispasr_registry_lookup_abi(name) for full details. Mirrors the
// shape of crispasr_session_available_backends().
CA_EXPORT int crispasr_registry_list_backends_abi(char* out_csv, int32_t out_cap) {
    if (!out_csv || out_cap <= 0)
        return -1;
    std::string acc;
    const int n = crispasr_registry_count();
    for (int i = 0; i < n; i++) {
        CrispasrRegistryEntry e;
        if (!crispasr_registry_get_at(i, e))
            continue;
        if (!acc.empty())
            acc.push_back(',');
        acc += e.backend;
    }
    if ((int)acc.size() + 1 > out_cap)
        return -2;
    std::memcpy(out_csv, acc.data(), acc.size());
    out_csv[acc.size()] = '\0';
    return (int)acc.size();
}

// #433: capability ("verb") lookup. detect_backend() names the backend and says
// nothing about what it can DO, so a caller learns "voxcpm" and still cannot
// tell that it does both TTS and S2S, or that gemma does ASR and translate.
//
// The authoritative data is each adapter's capabilities(), but those adapters
// compile into the crispasr executable rather than libcrispasr, so they are not
// reachable from here. src/core/backend_caps_table.h mirrors the binary's own
// `--list-backends-json` output and CI fails on drift — same arrangement as
// omnivoice_lang_table.h. The binary stays the source of truth; this only makes
// the answer linkable.
CA_EXPORT int crispasr_backend_caps_abi(const char* backend, char* out_csv, int32_t out_cap) {
    if (!backend || !out_csv || out_cap <= 0)
        return -1;
    const std::string runtime = core_backend::canonical_runtime_name(backend);
    for (int i = 0; i < core_backend_caps::k_backend_caps_count; ++i) {
        const auto& e = core_backend_caps::k_backend_caps[i];
        if (runtime != e.name)
            continue;
        const size_t n = std::strlen(e.caps_csv);
        if ((int)n + 1 > out_cap)
            return -2;
        std::memcpy(out_csv, e.caps_csv, n);
        out_csv[n] = '\0';
        return (int)n;
    }
    return -3; // unknown backend — distinct from "known backend, no capabilities"
}

// Every backend and its verbs in one call, so a binding can answer "what can I
// do with this file?" without shelling out to the CLI and parsing stdout.
// Lines are "<name>\t<caps_csv>\n"; a line with an empty second field is a
// backend that declares no capabilities, which is different from absent.
CA_EXPORT int crispasr_backend_caps_list_abi(char* out_buf, int32_t out_cap) {
    // A (nullptr, 0) call is a SIZE PROBE, not an error: it returns the negative
    // required size so a caller can allocate exactly once. Without this the
    // caller has to guess a buffer size and hope, and a guess that is too small
    // is indistinguishable from a genuine failure.
    const bool probe = (out_buf == nullptr || out_cap <= 0);
    std::string acc;
    for (int i = 0; i < core_backend_caps::k_backend_caps_count; ++i) {
        const auto& e = core_backend_caps::k_backend_caps[i];
        acc += e.name;
        acc.push_back('\t');
        acc += e.caps_csv;
        acc.push_back('\n');
    }
    if (probe || (int)acc.size() + 1 > out_cap)
        return -(int)(acc.size() + 1); // negative required size, so callers can size the buffer
    std::memcpy(out_buf, acc.data(), acc.size());
    out_buf[acc.size()] = '\0';
    return (int)acc.size();
}

CA_EXPORT int crispasr_suitability_json_abi(const char* backend, const char* cache_dir, const char* accepted_license,
                                            char* out_json, int32_t out_cap) {
    const std::string cdir = cache_dir ? cache_dir : "";
    const std::string lic = accepted_license ? accepted_license : "";
    std::string json;
    if (backend && *backend) {
        CrispasrSuitabilityRequest req;
        req.cache_dir_override = cdir;
        req.accepted_license = lic;
        json = crispasr_suitability_one_json(backend, req);
    } else {
        json = crispasr_suitability_all_json(cdir, lic);
    }
    const bool probe = (out_json == nullptr || out_cap <= 0);
    if (probe || (int)json.size() + 1 > out_cap)
        return -(int)(json.size() + 1);
    std::memcpy(out_json, json.data(), json.size());
    out_json[json.size()] = '\0';
    return (int)json.size();
}

CA_EXPORT int crispasr_suitability_check_abi(const char* backend, const char* request_json, const char* cache_dir,
                                             const char* accepted_license, char* out_json, int32_t out_cap) {
    if (!backend || !*backend)
        return -1;
    CrispasrSuitabilityRequest req;
    if (request_json && *request_json) {
        if (!crispasr_suitability_parse_request_json(request_json, req))
            return -4;
    }
    req.cache_dir_override = cache_dir ? cache_dir : "";
    req.accepted_license = accepted_license ? accepted_license : "";
    const std::string json = crispasr_suitability_one_json(backend, req);
    const bool probe = (out_json == nullptr || out_cap <= 0);
    if (probe || (int)json.size() + 1 > out_cap)
        return -(int)(json.size() + 1);
    std::memcpy(out_json, json.data(), json.size());
    out_json[json.size()] = '\0';
    return (int)json.size();
}

CA_EXPORT int crispasr_registry_default_bundle_info_abi(const char* backend, char* out_backend, int32_t backend_cap,
                                                        char* out_license, int32_t license_cap,
                                                        int32_t* out_requires_acceptance) {
    if (!backend || !out_backend || backend_cap <= 0 || !out_license || license_cap <= 0 || !out_requires_acceptance)
        return -1;
    CrispasrRegistryBundle bundle;
    if (!crispasr_registry_default_bundle(backend, bundle))
        return 0;
    if ((int)bundle.backend.size() + 1 > backend_cap || (int)bundle.license.size() + 1 > license_cap)
        return -2;
    std::memcpy(out_backend, bundle.backend.c_str(), bundle.backend.size());
    out_backend[bundle.backend.size()] = '\0';
    std::memcpy(out_license, bundle.license.c_str(), bundle.license.size());
    out_license[bundle.license.size()] = '\0';
    *out_requires_acceptance = bundle.requires_license_acceptance ? 1 : 0;
    return (int)bundle.artifacts.size();
}

CA_EXPORT int crispasr_registry_default_bundle_artifact_abi(const char* backend, int32_t index, int32_t* out_kind,
                                                            char* out_filename, int32_t filename_cap, char* out_url,
                                                            int32_t url_cap, char* out_size, int32_t size_cap) {
    if (!backend || index < 0 || !out_kind || !out_filename || filename_cap <= 0 || !out_url || url_cap <= 0 ||
        !out_size || size_cap <= 0)
        return -1;
    CrispasrRegistryBundle bundle;
    if (!crispasr_registry_default_bundle(backend, bundle) || index >= (int32_t)bundle.artifacts.size())
        return 1;
    const CrispasrRegistryArtifact& artifact = bundle.artifacts[index];
    if ((int)artifact.filename.size() + 1 > filename_cap || (int)artifact.url.size() + 1 > url_cap ||
        (int)artifact.approx_size.size() + 1 > size_cap)
        return 2;
    *out_kind = (int32_t)artifact.kind;
    std::memcpy(out_filename, artifact.filename.c_str(), artifact.filename.size());
    out_filename[artifact.filename.size()] = '\0';
    std::memcpy(out_url, artifact.url.c_str(), artifact.url.size());
    out_url[artifact.url.size()] = '\0';
    std::memcpy(out_size, artifact.approx_size.c_str(), artifact.approx_size.size());
    out_size[artifact.approx_size.size()] = '\0';
    return 0;
}

CA_EXPORT int crispasr_session_result_n_segments(crispasr_session_result* r) {
    return r ? (int)r->segments.size() : 0;
}
CA_EXPORT const char* crispasr_session_result_segment_text(crispasr_session_result* r, int i) {
    return (r && i >= 0 && i < (int)r->segments.size()) ? r->segments[i].text.c_str() : "";
}
CA_EXPORT int64_t crispasr_session_result_segment_t0(crispasr_session_result* r, int i) {
    return (r && i >= 0 && i < (int)r->segments.size()) ? r->segments[i].t0 : 0;
}
CA_EXPORT int64_t crispasr_session_result_segment_t1(crispasr_session_result* r, int i) {
    return (r && i >= 0 && i < (int)r->segments.size()) ? r->segments[i].t1 : 0;
}
CA_EXPORT const char* crispasr_session_result_segment_speaker(crispasr_session_result* r, int i) {
    return (r && i >= 0 && i < (int)r->segments.size()) ? r->segments[i].speaker.c_str() : "";
}
CA_EXPORT int crispasr_session_result_n_words(crispasr_session_result* r, int i_seg) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return 0;
    return (int)r->segments[i_seg].words.size();
}
CA_EXPORT const char* crispasr_session_result_word_text(crispasr_session_result* r, int i_seg, int i_word) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return "";
    auto& ws = r->segments[i_seg].words;
    return (i_word >= 0 && i_word < (int)ws.size()) ? ws[i_word].text.c_str() : "";
}
CA_EXPORT int64_t crispasr_session_result_word_t0(crispasr_session_result* r, int i_seg, int i_word) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return 0;
    auto& ws = r->segments[i_seg].words;
    return (i_word >= 0 && i_word < (int)ws.size()) ? ws[i_word].t0 : 0;
}
CA_EXPORT int64_t crispasr_session_result_word_t1(crispasr_session_result* r, int i_seg, int i_word) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return 0;
    auto& ws = r->segments[i_seg].words;
    return (i_word >= 0 && i_word < (int)ws.size()) ? ws[i_word].t1 : 0;
}
// Per-word probability (confidence) in [0, 1]. Backends that don't
// emit per-word probabilities populate this with 1.0 at construction
// time, so consumers can render uniformly when the backend is silent.
// Returns -1.0 on out-of-range so callers can distinguish "no data"
// from "100% confident".
CA_EXPORT float crispasr_session_result_word_p(crispasr_session_result* r, int i_seg, int i_word) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return -1.0f;
    auto& ws = r->segments[i_seg].words;
    return (i_word >= 0 && i_word < (int)ws.size()) ? ws[i_word].p : -1.0f;
}

// Additive ABI: result storage stays opaque; token bytes belong to the result.
CA_EXPORT int crispasr_session_result_n_tokens(crispasr_session_result* r, int i_seg) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return 0;
    return (int)r->segments[i_seg].tokens.size();
}
CA_EXPORT const char* crispasr_session_result_token_text(crispasr_session_result* r, int i_seg, int i_token) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return "";
    const auto& ts = r->segments[i_seg].tokens;
    return (i_token >= 0 && i_token < (int)ts.size()) ? ts[i_token].text.c_str() : "";
}
CA_EXPORT int64_t crispasr_session_result_token_t0(crispasr_session_result* r, int i_seg, int i_token) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return -1;
    const auto& ts = r->segments[i_seg].tokens;
    return (i_token >= 0 && i_token < (int)ts.size()) ? ts[i_token].t0 : -1;
}
CA_EXPORT int64_t crispasr_session_result_token_t1(crispasr_session_result* r, int i_seg, int i_token) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return -1;
    const auto& ts = r->segments[i_seg].tokens;
    return (i_token >= 0 && i_token < (int)ts.size()) ? ts[i_token].t1 : -1;
}
CA_EXPORT float crispasr_session_result_token_p(crispasr_session_result* r, int i_seg, int i_token) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return -1.0f;
    const auto& ts = r->segments[i_seg].tokens;
    return (i_token >= 0 && i_token < (int)ts.size()) ? ts[i_token].p : -1.0f;
}

CA_EXPORT void crispasr_free_aligner_cache(void) {
    crispasr_aligner_free_cache();
}

// Whisper's per-segment no-speech probability (the <|nospeech|> token
// posterior), in [0, 1]. Only the whisper backend populates it; other
// backends and out-of-range indices return the -1.0 sentinel so callers can
// tell "unavailable" apart from a genuine low probability.
CA_EXPORT float crispasr_session_result_segment_no_speech_prob(crispasr_session_result* r, int i_seg) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return -1.0f;
    return r->segments[i_seg].no_speech_prob;
}

// Per-frame CTC logits (opted in via crispasr_session_set_return_logits) for
// backends that produce a dense CTC grid (Omni CTC, wav2vec2/hubert/data2vec,
// canary-ctc, FireRed-ASR). Shape is n_logit_vocab × n_logit_frames;
// crispasr_session_result_logits returns a frame-major buffer
// (logits[t * n_logit_vocab + v]) valid for that many floats, or NULL when none
// were captured. Raw pre-softmax for Omni & wav2vec2; log-probabilities for
// canary-ctc. FireRed-ASR returns raw scores from the auxiliary head.
// The result owns the buffer and releases it in crispasr_session_result_free.
CA_EXPORT int crispasr_session_result_n_logit_frames(crispasr_session_result* r) {
    return r ? r->n_logit_frames : 0;
}
CA_EXPORT int crispasr_session_result_n_logit_vocab(crispasr_session_result* r) {
    return r ? r->n_logit_vocab : 0;
}
CA_EXPORT const float* crispasr_session_result_logits(crispasr_session_result* r) {
    return (r && !r->logits.empty()) ? r->logits.data() : nullptr;
}

// Top-N alternative candidates for the word's first content token.
// Returns 0 / "" / 0.0f when alts weren't captured (alt_n was 0, the
// backend doesn't produce alts, or indices are out of range). Ordered
// descending by p.
CA_EXPORT int crispasr_session_result_word_n_alts(crispasr_session_result* r, int i_seg, int i_word) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return 0;
    auto& ws = r->segments[i_seg].words;
    if (i_word < 0 || i_word >= (int)ws.size())
        return 0;
    return (int)ws[i_word].alts.size();
}

CA_EXPORT const char* crispasr_session_result_word_alt_text(crispasr_session_result* r, int i_seg, int i_word,
                                                            int i_alt) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return "";
    auto& ws = r->segments[i_seg].words;
    if (i_word < 0 || i_word >= (int)ws.size())
        return "";
    auto& alts = ws[i_word].alts;
    if (i_alt < 0 || i_alt >= (int)alts.size())
        return "";
    return alts[i_alt].text.c_str();
}

CA_EXPORT float crispasr_session_result_word_alt_p(crispasr_session_result* r, int i_seg, int i_word, int i_alt) {
    if (!r || i_seg < 0 || i_seg >= (int)r->segments.size())
        return 0.0f;
    auto& ws = r->segments[i_seg].words;
    if (i_word < 0 || i_word >= (int)ws.size())
        return 0.0f;
    auto& alts = ws[i_word].alts;
    if (i_alt < 0 || i_alt >= (int)alts.size())
        return 0.0f;
    return alts[i_alt].p;
}

CA_EXPORT void crispasr_session_result_free(crispasr_session_result* r) {
    if (r)
        delete r;
}

// ---------------------------------------------------------------------------
// TTS synthesis (vibevoice, qwen3-tts)
// ---------------------------------------------------------------------------
//
// `crispasr_session_synthesize` returns malloc'd float32 PCM at 24 kHz mono.
// `*out_n_samples` is set on success. Caller frees with `crispasr_pcm_free`.
// Returns nullptr if the active backend doesn't support TTS or synthesis fails.
//
// `crispasr_session_set_voice` accepts the active backend's native voice
// format: a baked voice pack/profile, a preset name, or a *.wav reference.
// Backends that condition on a reference transcript consume it through
// `ref_text_or_null`.
//
// `crispasr_session_set_codec_path` forwards the companion GGUF path to the
// active backend (including OmniVoice's tokenizer and Chatterbox's S3Gen).
// For Zonos and Dia the codec is auto-discovered as a sibling on open;
// call this only to override the discovered path.

CA_EXPORT int crispasr_session_set_parakeet_att_context(crispasr_session* s, int left, int right) {
    // Issue #257: parakeet/canary local-attention window (encoder frames) — NeMo
    // change_attention_model("rel_pos_local_attn", [L,R]); bounds long-audio
    // encoder VRAM. Pass INT_MIN,INT_MIN to clear (use the model default);
    // negative values = full attention. Applied before each transcribe.
    if (!s)
        return -1;
    s->parakeet_att_context_left = left;
    s->parakeet_att_context_right = right;
#ifdef CA_HAVE_PARAKEET
    if (s->parakeet_ctx && left != INT_MIN && right != INT_MIN)
        parakeet_set_att_context(s->parakeet_ctx, left, right);
#endif
    return 0;
}

CA_EXPORT int crispasr_session_set_audio_ctx(crispasr_session* s, int audio_ctx) {
    if (!s || audio_ctx < 0)
        return -1;
    s->audio_ctx = audio_ctx;
    return 0;
}

CA_EXPORT int crispasr_session_set_hikari_refresh_stride(crispasr_session* s, int stride) {
    if (!s || stride < 0)
        return -1;
    s->hikari_refresh_stride = stride;
#ifdef CA_HAVE_HIKARI
    if (s->hikari_ctx) {
        hikari_set_refresh_stride(s->hikari_ctx, stride);
    }
#endif
    return 0;
}

CA_EXPORT int crispasr_session_set_codec_path(crispasr_session* s, const char* path) {
    if (!s || !path)
        return -1;
#ifdef CA_HAVE_MELOTTS // uses ov2
#ifdef CA_HAVE_OPEN_VOICE2
    if (s->melotts_ctx) {
        // already loaded
        if (s->ov2_ctx) {
            return 0;
        }

        FILE* test = fopen(path, "rb");
        if (test) {
            fclose(test);
            auto cp = openvoice2_context_default_params();

            cp.n_threads = s->n_threads;
            cp.use_gpu = s->use_gpu;

            s->ov2_ctx = openvoice2_init_from_file(path, cp);

            if (s->ov2_ctx) {
                const char* dd = crispasr_env::get("CRISPASR_OV2_DUMP_DIR");
                if (dd) {
                    openvoice2_set_dump_dir(s->ov2_ctx, dd);
                }
                fprintf(stderr, "crispasr[melo-tts]: OpenVoice2 TCC loaded as codec from '%s'\n", path);
                return 0;
            }
        }

        fprintf(stderr, "crispasr[melo-tts]: failed loading codec model path '%s' as OpenVoice2 TCC\n", path);
        return -1;
    }
#endif
#endif
#ifdef CA_HAVE_POKKA
    if (s->pokka_tts_ctx) {
        // Japanese companions (cstr/pokka-ja-dict): pokka-ja-sudachi.gguf (or its extracted directory, with
        // system.dic) sets Sudachi; anything else the Open JTalk dictionary (pokka-ja-dict.gguf / directory).
        const std::string p = path;
        bool sudachi = false;
        if (p.size() > 5 && p.compare(p.size() - 5, 5, ".gguf") == 0) {
            gguf_init_params gp{true, nullptr};
            if (gguf_context* g = gguf_init_from_file(path, gp)) {
                const int64_t k = gguf_find_key(g, "general.architecture");
                sudachi = k >= 0 && std::string(gguf_get_val_str(g, k)) == "pokka-ja-sudachi";
                gguf_free(g);
            }
        } else if (FILE* f = fopen((p + "/system.dic").c_str(), "rb")) {
            fclose(f);
            sudachi = true;
        }
        return sudachi ? pokka_tts_set_ja_sudachi(s->pokka_tts_ctx, path)
                       : pokka_tts_set_ja_dict(s->pokka_tts_ctx, path);
    }
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx)
        return qwen3_tts_set_codec_path(s->qwen3_tts_ctx, path);
#endif
#ifdef CA_HAVE_MOSS_TTS
    if (s->moss_tts_ctx)
        return moss_tts_set_codec_path(s->moss_tts_ctx, path) ? 0 : -1;
#endif
#ifdef CA_HAVE_MOSS_TTS_LOCAL
    if (s->moss_tts_local_ctx)
        return moss_tts_local_set_codec_path(s->moss_tts_local_ctx, path) ? 0 : -1;
#endif
#ifdef CA_HAVE_OMNIVOICE
    if (s->omnivoice_ctx)
        return omnivoice_set_tokenizer_path(s->omnivoice_ctx, path);
#endif
#ifdef CA_HAVE_MINI_OMNI2
    if (s->mini_omni2_ctx) {
        if (!mini_omni2_load_snac(s->mini_omni2_ctx, path)) {
            fprintf(stderr, "crispasr[mini-omni2]: failed loading SNAC codec from '%s'\n", path);
            return -1;
        }
        return 0;
    }
#endif
#ifdef CA_HAVE_ORPHEUS
    if (s->orpheus_ctx) {
        int rc = orpheus_set_codec_path(s->orpheus_ctx, path);
        if (rc == 0)
            s->orpheus_codec_loaded = true;
        return rc;
    }
#endif
#ifdef CA_HAVE_MIMO_ASR
    // mimo-asr needs the mimo_tokenizer companion before transcribe
    // can run. Reuse the same setter the other companion-needing
    // backends do — call right after open(), pass mimo-tokenizer-*.gguf.
    if (s->mimo_asr_ctx)
        return mimo_asr_set_tokenizer_path(s->mimo_asr_ctx, path);
#endif
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx)
        return chatterbox_set_s3gen_path(s->chatterbox_ctx, path);
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx)
        return tada_set_codec_path(s->tada_ctx, path);
#endif
#ifdef CA_HAVE_OUTETTS
    if (s->outetts_ctx)
        return outetts_set_codec_path(s->outetts_ctx, path);
#endif
#ifdef CA_HAVE_ZONOS
    if (s->zonos_ctx) {
        zonos_tts_set_codec_path(s->zonos_ctx, path);
        return 0;
    }
#endif
#ifdef CA_HAVE_DIA
    if (s->dia_tts_ctx) {
        dia_tts_set_codec_path(s->dia_tts_ctx, path);
        return 0;
    }
#endif
#ifdef CA_HAVE_IRODORI_TTS
    if (s->irodori_ctx)
        return irodori_tts_set_codec_path(s->irodori_ctx, path);
#endif
#ifdef CA_HAVE_INDEXTTS
    // indextts routes its BigVGAN vocoder companion (indextts-bigvgan)
    // through the shared codec-path setter, same as qwen3-tts/orpheus.
    if (s->indextts_ctx)
        return indextts_set_vocoder_path(s->indextts_ctx, path);
#endif
    return 0; // not applicable
}

#if defined(CA_HAVE_INDEXTTS) || defined(CA_HAVE_VOXCPM2) || defined(CA_HAVE_POCKET) || defined(CA_HAVE_TADA)
// crispasr_audio_load lives in crispasr_audio.cpp (same shared lib);
// forward-declare it so set_voice can decode a reference WAV without
// pulling in the audio header.
// crispasr_audio_load_at_rate resamples directly to the requested rate,
// avoiding the quality-degrading 16k→Nk double-resample path.
extern "C" int crispasr_audio_load(const char* path, float** out_pcm, int* out_samples, int* out_sample_rate);
extern "C" int crispasr_audio_load_at_rate(const char* path, int target_rate, float** out_pcm, int* out_samples,
                                           int* out_sample_rate);
#endif

// #432: set the reference voice from IN-MEMORY samples.
//
// rslife: passing a reference only as a path "forces going through filesystem
// IO and creating temporary files when a segment of a wav file needs to be
// passed" — you have the PCM in hand, and the API makes you write it out.
//
// WHY THIS DELEGATES THROUGH THE PATH FUNCTION RATHER THAN CALLING BACKENDS
// DIRECTLY. Seven backends already take PCM (f5_tts_set_reference,
// pocket_tts_set_voice, moss_tts_set_reference_wav, miotts_set_reference,
// irodori_tts_set_reference, ...), so a direct route is tempting and would
// avoid the write. It would also bypass crispasr_session_set_voice's consent
// and Art. 50(4) marking logic, which is keyed on the reference's provenance
// and emits the [CONSENT] audit line. Skipping that for the in-memory path
// would make the compliance trail depend on WHICH OVERLOAD a caller happened
// to use, which is precisely the kind of silent gap #435's phonemizer had.
// One behaviour, one audit trail.
//
// So the write still happens — but inside the library, once, in the system temp
// directory. Some backends (VibeVoice) keep only the PATH and read the WAV at
// synthesis time (#608), so the file lives until the next set_voice_samples
// call or crispasr_session_close; a failed set_voice removes it at once. The
// caller's problem (materialising and reaping temp files around a Vec<f32>) is
// solved; the library's own IO is an implementation detail that per-backend PCM
// routes can remove later without changing this signature.
CA_EXPORT int crispasr_session_set_voice_samples(crispasr_session* s, const float* pcm, int32_t n_samples,
                                                 int32_t sample_rate, const char* ref_text_or_null) {
    if (!s || !pcm || n_samples <= 0 || sample_rate <= 0)
        return -1;

    std::string wav = crispasr_make_wav_int16(pcm, (int)n_samples, (int)sample_rate);
    if (wav.empty())
        return -1;

    std::error_code ec;
    std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    if (ec)
        return -1;
    // Distinct per call and per process: two sessions setting a voice at once
    // must not race on one filename, and a leftover from a crashed run must not
    // be silently adopted as this call's reference.
    // A steady-clock stamp plus an in-process counter, rather than a PID: it is
    // unique across concurrent calls in this process and across processes
    // without needing a getpid()/GetCurrentProcessId() split.
    static std::atomic<uint64_t> seq{0};
    const auto stamp = (unsigned long long)std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path tmp = dir / ("crispasr-voice-" + std::to_string(stamp) + "-" +
                                             std::to_string((unsigned long long)seq.fetch_add(1)) + ".wav");

    {
        std::ofstream f(tmp, std::ios::binary);
        if (!f)
            return -1;
        f.write(wav.data(), (std::streamsize)wav.size());
        if (!f)
            return -1;
    }

    const int rc = crispasr_session_set_voice(s, tmp.string().c_str(), ref_text_or_null);
    if (rc != 0) {
        std::filesystem::remove(tmp, ec); // nothing references it
        return rc;
    }
    if (!s->last_voice_samples_tmp_wav.empty()) {
        // The previous reference is superseded; its backend state was replaced above.
        std::filesystem::remove(s->last_voice_samples_tmp_wav, ec); // best effort
    }
    s->last_voice_samples_tmp_wav = tmp;
    return rc;
}

CA_EXPORT int crispasr_session_set_voice(crispasr_session* s, const char* path, const char* ref_text_or_null) {
    if (!s || !path)
        return -1;
    auto ends_with_wav = [](const char* p) {
        size_t n = std::strlen(p);
        if (n < 4)
            return false;
        const char* tail = p + n - 4;
        return (tail[0] == '.' && (tail[1] == 'w' || tail[1] == 'W') && (tail[2] == 'a' || tail[2] == 'A') &&
                (tail[3] == 'v' || tail[3] == 'V'));
    };
    auto ends_with_npz = [](const char* p) {
        size_t n = std::strlen(p);
        if (n < 4)
            return false;
        const char* tail = p + n - 4;
        return (tail[0] == '.' && (tail[1] == 'n' || tail[1] == 'N') && (tail[2] == 'p' || tail[2] == 'P') &&
                (tail[3] == 'z' || tail[3] == 'Z'));
    };
    auto ends_with_safetensors = [](const char* p) {
        static const char suffix[] = ".safetensors";
        size_t n = std::strlen(p), m = sizeof(suffix) - 1;
        if (n < m)
            return false;
        for (size_t i = 0; i < m; ++i)
            if (std::tolower((unsigned char)p[n - m + i]) != suffix[i])
                return false;
        return true;
    };

#ifdef CA_HAVE_BT2_TTS
    std::vector<float> bt2_ref_pcm;
    std::string bt2_ref_text;
    if (s->bt2_ctx) {
        // Stash a 24 kHz mono reference for voice cloning.
        if (!ends_with_wav(path)) {
            fprintf(stderr, "crispasr[bt2-tts]: expected a wav file instead of '%s' as a reference\n", path);
            return -2;
        }
        // ref_text is required
        std::string ref_text = ref_text_or_null ? ref_text_or_null : "";
        if (ref_text.empty()) {
            fprintf(stderr,
                    "crispasr[bt2-tts]: cloning from '%s' needs a transcript of that clip, and none "
                    "was given.\n"
                    "  Pass the exact transcript as the ref_text argument.\n",
                    path);
            return -2;
        }
        float* pcm = nullptr;
        int input_sr = crispasr_session_input_sample_rate(s);
        int n = 0, sr = 0;
        if (crispasr_audio_load_at_rate(path, input_sr, &pcm, &n, &sr) != 0 || !pcm || n <= 0) {
            fprintf(stderr, "crispasr[bt2-tts]: got a error loading '%s' as a reference\n", path);
            if (pcm)
                free(pcm);
            return -1;
        }
        bt2_ref_pcm.assign(pcm, pcm + n);
        free(pcm);
        bt2_ref_text = std::move(ref_text);
    }
#endif

    // Record whether this is a voice CLONE (reference WAV) as opposed to a
    // preset/bank voice name. Every backend arm below reaches the same
    // conclusion from the same test, so it is done once here — the arms then
    // only have to apply the voice, not re-derive its legal character.
    //
    // Unlike the CLI (--i-have-rights) and the server (consent_attestation),
    // the ABI does NOT refuse an unattested clone. That is deliberate: consent
    // to clone a voice is a personality-rights/GDPR matter rather than an AI
    // Act duty, the caller here is an integrator who has read this header, and
    // #312 is the standing lesson on what a hard refusal does to a surface with
    // many downstream clients (a 400 on unattested requests took out voice
    // cloning for every Subtitle Edit build up to v5.1.0-rc16, for four days).
    // What the ABI does instead is leave an audit trail.
    //
    // That trail only exists if the clone is RECOGNISED. `ends_with_wav` alone
    // missed every .gguf voice pack baked from a real recording — chatterbox
    // clones only that way and has no .wav path at all — so its [CONSENT] line
    // and the Art. 50(4) [MARKING] warning below silently never fired for the
    // pack-based clone paths. Classify by provenance instead: the shared
    // predicate reads the baker's crispasr.voice.cloned_from_recording stamp.
    // (`ends_with_wav` is still used by the arms below for backend routing —
    // that is a file-format question, not a legal one.)
    // The bank path matters here for the same reason it does on the CLI: with
    // cosyvoice3 loaded, `path` is usually an entry name inside voices.gguf
    // rather than a file, and every entry in that bundle is a baked clone.
    const crispasr_voice::CloneDecision voice_decision = crispasr_voice::classify_voice(
        path, /*voice_dir=*/std::string(), /*baked_from_wav_this_run=*/false, s->cosyvoice3_voices_path);
    s->voice_is_clone = voice_decision.is_clone;
    s->voice_pack_identity = voice_decision.pack_identity;
    s->voice_path = path;
    // Any voice change invalidates the cached neutral-voice disclosure.
    s->disclaimer_pcm.clear();
    s->disclaimer_pcm.shrink_to_fit();
    if (s->voice_is_clone && !s->logged_clone_consent) {
        s->logged_clone_consent = true;
        std::time_t t = std::time(nullptr);
        char ts[64];
        std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S%z", std::localtime(&t));
        // Strip newlines so a crafted path can't forge extra audit lines.
        std::string safe = path;
        for (char& c : safe)
            if (c == '\n' || c == '\r')
                c = ' ';
        fprintf(stderr,
                "[CONSENT] ts=%s scope=abi voice=\"%s\" attestation=(none — the ABI does not gate cloning; "
                "the integrator affirms they have the speaker's consent)\n",
                ts, safe.c_str());
    }
#ifdef CA_HAVE_MIOTTS
    if (s->miotts_ctx)
        return miotts_load_preset_embedding(s->miotts_ctx, path);
#endif
#ifdef CA_HAVE_ZONOS3
    if (s->zonos3_ctx)
        return zonos3_tts_load_speaker_embedding(s->zonos3_ctx, path);
#endif
#ifdef CA_HAVE_VOXTRAL_TTS
    if (s->voxtral_tts_ctx) {
        // `path` is a preset voice name (e.g. "fr_female"); applied at synthesize.
        s->voxtral_tts_voice = path;
        return 0;
    }
#endif
#ifdef CA_HAVE_SUPERTONIC
    if (s->supertonic_ctx) {
        // `path` is a preset name (F1..F5 / M1..M5); Supertonic-3 has no cloning.
        return supertonic_set_voice(s->supertonic_ctx, path);
    }
#endif
#ifdef CA_HAVE_IRODORI_TTS
    if (s->irodori_ctx) {
        // Stash a 48 kHz mono reference for voice cloning.
        if (!ends_with_wav(path)) {
            fprintf(stderr, "crispasr[irodori-tts]: expected a wav file instead of '%s' as a reference\n", path);
            return -2;
        }
        float* pcm = nullptr;
        int input_sr = crispasr_session_input_sample_rate(s);
        int n = 0, sr = 0;
        if (crispasr_audio_load_at_rate(path, input_sr, &pcm, &n, &sr) != 0 || !pcm || n <= 0) {
            fprintf(stderr, "crispasr[irodori-tts]: got a error loading '%s' as a reference\n", path);
            if (pcm)
                free(pcm);
            return -1;
        }
        if (irodori_tts_set_reference(s->irodori_ctx, pcm, n, sr)) {
            free(pcm);
            fprintf(stderr, "crispasr[irodori-tts]: got a error setting pcm data from '%s' as a reference\n", path);
            return -1;
        }
        free(pcm);
        return 0;
    }
#endif
#ifdef CA_HAVE_MELOTTS
    if (s->melotts_ctx) {
#ifdef CA_HAVE_OPEN_VOICE2
        // Stash a 22050 Hz mono reference for voice cloning.
        if (!ends_with_wav(path)) {
            fprintf(stderr, "crispasr[melo-tts]: expected a wav file instead of '%s' as a reference\n", path);
            return -2;
        }
        if (!s->ov2_ctx) {
            fprintf(stderr, "crispasr[melo-tts]: OpenVoice2 model must be loaded as a codec for voice cloning\n");
            return -2;
        }
        float* pcm = nullptr;
        int input_sr = crispasr_session_input_sample_rate(s);
        int n = 0, sr = 0;
        if (crispasr_audio_load_at_rate(path, input_sr, &pcm, &n, &sr) != 0 || !pcm || n <= 0) {
            fprintf(stderr, "crispasr[melo-tts]: got a error loading '%s' as a reference\n", path);
            if (pcm)
                free(pcm);
            return -1;
        }
        s->ov2_ref_pcm.assign(pcm, pcm + n);
        free(pcm);
        return 0;
#else
        fprintf(stderr, "melo-tts requires OpenVoice2 for voice cloning.\n");
        return -2;
#endif
    }
#endif
#ifdef CA_HAVE_BT2_TTS
    if (s->bt2_ctx) {
        s->bt2_ref_pcm.swap(bt2_ref_pcm);
        s->bt2_ref_text.swap(bt2_ref_text);
        return 0;
    }
#endif
#ifdef CA_HAVE_BARK
    if (s->bark_ctx && path) {
        if (!ends_with_npz(path)) {
            fprintf(stderr, "crispasr[bark]: expected an '.npz' but '%s' was passed\n", path);
            return -2;
        }
        //bark_clear_speaker(s->bark_ctx);
        if (bark_set_speaker_npz(s->bark_ctx, path)) {
            fprintf(stderr, "crispasr[bark]: failed to load speaker from '%s'\n", path);
            return -1;
        }
        return 0;
    }
#endif
#ifdef CA_HAVE_COSYVOICE3
    if (s->cosyvoice3_ctx) {
        // `path` is either a baked-bank voice name (e.g. "fleurs-en") or a
        // *.wav clone reference; for a WAV, ref_text_or_null is required and
        // is consumed at synthesize time by cosyvoice3_tts_synth_from_wav.
        s->cosyvoice3_voice = path;
        s->cosyvoice3_ref_text = ref_text_or_null ? ref_text_or_null : "";
        if (ends_with_wav(path) && s->cosyvoice3_ref_text.empty()) {
            // #334: the CLI auto-transcribes a reference clip when --ref-text is
            // omitted and caches the result beside the WAV. That cache is
            // library-side (core/tts_ref_cache.h) and mtime-validated against
            // the clip, so the session can reuse it even though it cannot run
            // ASR itself — the CLI helper builds a second CrispasrBackend,
            // which this layer has no access to.
            //
            // So: a clip already prepared through the CLI now clones through
            // the session API too, instead of failing on a transcript that has
            // in fact already been computed and is sitting next to the file.
            const std::string cache_path = crispasr_ref_cache::path_for(path, crispasr_ref_cache::kCv3RefTextSuffix);
            std::vector<uint32_t> shape;
            std::vector<uint8_t> payload;
            if (!crispasr_ref_cache::disabled() &&
                crispasr_ref_cache::load(cache_path, path, crispasr_ref_cache::kCv3RefTextSuffix, shape, payload) &&
                !payload.empty()) {
                s->cosyvoice3_ref_text.assign((const char*)payload.data(), payload.size());
                fprintf(stderr, "crispasr[cosyvoice3-tts]: using cached ref transcript '%s': '%s'\n",
                        cache_path.c_str(), s->cosyvoice3_ref_text.c_str());
                return 0;
            }
            // Still nothing. Say what to do — a bare -2 was the trap #334's
            // reporter hit from the other direction, and a transcript that does
            // not match the clip is worse than no transcript at all.
            fprintf(stderr,
                    "crispasr[cosyvoice3-tts]: cloning from '%s' needs a transcript of that clip, and none "
                    "was given.\n"
                    "  Pass the exact transcript as the ref_text argument, or run the clip through the CLI "
                    "once\n"
                    "  (crispasr --backend cosyvoice3-tts --voice %s ...) which transcribes it and caches the\n"
                    "  result at '%s' for this API to reuse.\n"
                    "  An approximate transcript is worse than none: the talker infers the speaker's rate from\n"
                    "  it and will rush or truncate the line (#334).\n",
                    path, path, cache_path.c_str());
            return -2; // WAV cloning needs a reference transcription
        }
        return 0;
    }
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_ctx) {
        if (ends_with_wav(path)) {
            // Keep references on the session context; never leak them to another session.
            vibevoice_set_reference_wav(s->vibevoice_ctx, path);
            return 0;
        }
        return vibevoice_load_voice(s->vibevoice_ctx, path);
    }
#endif
#ifdef CA_HAVE_KUGELAUDIO
    if (s->kugelaudio_ctx) {
        return kugelaudio_load_voice(s->kugelaudio_ctx, path);
    }
#endif
#ifdef CA_HAVE_ZONOS
    if (s->zonos_ctx) {
        return zonos_tts_set_voice(s->zonos_ctx, path);
    }
#endif
#ifdef CA_HAVE_CONFUCIUS4_TTS
    if (s->confucius4_ctx) {
        // Native CAMPPlus style + 22.05 kHz prompt mel from the reference WAV.
        // T2S condition_emb additionally needs w2v-BERT features
        // (CRISPASR_CONFUCIUS4_COND_DIR) until that encoder is native.
        if (!ends_with_wav(path))
            return -2;
        return confucius4_tts_set_voice_path(s->confucius4_ctx, path);
    }
#endif
#ifdef CA_HAVE_FIREREDTTS3
    if (s->fireredtts3_ctx) {
        // ICL voice cloning: reference WAV + its transcript. The transcript is
        // REQUIRED (it is prepended to the target text); pass it as
        // ref_text_or_null.
        if (!ends_with_wav(path))
            return -2;
        if (!ref_text_or_null || !*ref_text_or_null)
            return -3;
        std::vector<float> pcm;
        int sr = 0;
        if (!crispasr::core::read_wav_mono_pcm16(path, pcm, sr) || pcm.empty())
            return -1;
        if (sr != 16000)
            pcm = core_audio::resample_polyphase(pcm.data(), (int)pcm.size(), sr, 16000);
        if (fireredtts3_tts_set_voice_pcm(s->fireredtts3_ctx, pcm.data(), (int)pcm.size()) != 0)
            return -1;
        return fireredtts3_tts_set_ref_text(s->fireredtts3_ctx, ref_text_or_null);
    }
#endif
#ifdef CA_HAVE_DOTS_TTS
    if (s->dots_tts_ctx) {
        // Voice cloning from a reference WAV (the speaker encoder was loaded at
        // open). Caller is responsible for consent (the CLI/server layer gates
        // it). ref_text is unused — dots.tts conditions on the CAM++ x-vector.
        if (!ends_with_wav(path))
            return -2;
        return dots_tts_set_voice_prompt(s->dots_tts_ctx, path);
    }
#endif
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx) {
        // Accept either a baked conditioning GGUF or a reference WAV. The
        // backend installs all available conditioning tensors atomically.
        return chatterbox_set_voice_from_wav(s->chatterbox_ctx, path);
    }
#endif
#ifdef CA_HAVE_OMNIVOICE
    if (s->omnivoice_ctx) {
        // OmniVoice cloning uses a WAV plus its transcript. An empty path
        // clears an existing prompt, matching the native backend API.
        if (path[0] && !ends_with_wav(path))
            return -2;
        return omnivoice_set_voice_prompt(s->omnivoice_ctx, path, ref_text_or_null);
    }
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx) {
        if (ends_with_wav(path)) {
            if (!ref_text_or_null)
                return -2;
            int rc = qwen3_tts_set_voice_prompt_with_text(s->qwen3_tts_ctx, path, ref_text_or_null);
            if (rc == 0)
                s->qwen3_tts_voice_loaded = true;
            return rc;
        }
        int rc = qwen3_tts_load_voice_pack(s->qwen3_tts_ctx, path);
        if (rc == 0)
            s->qwen3_tts_voice_loaded = true;
        return rc;
    }
#endif
#ifdef CA_HAVE_MOSS_TTS
    if (s->moss_tts_ctx) {
        // moss-tts clones from a reference WAV (no ref-text needed).
        return moss_tts_set_reference_wav_file(s->moss_tts_ctx, path) ? 0 : -1;
    }
#endif
#ifdef CA_HAVE_MOSS_TTS_LOCAL
    if (s->moss_tts_local_ctx) {
        if (!ends_with_wav(path))
            return -2;
        if (!moss_tts_local_can_clone(s->moss_tts_local_ctx)) {
            fprintf(stderr, "crispasr[moss-tts-local]: this codec GGUF is decode-only (no encoder tensors)\n");
            return -1;
        }
        float* pcm = nullptr;
        int input_sr = crispasr_session_input_sample_rate(s);
        int n = 0, sr = 0;
        if (crispasr_audio_load_at_rate(path, input_sr, &pcm, &n, &sr) != 0 || !pcm || n <= 0) {
            if (pcm)
                free(pcm);
            return -1;
        }

        int ref_n_vq = 0, ref_t_audio = 0;
        int32_t* ref_codes =
            moss_tts_local_encode_reference(s->moss_tts_local_ctx, pcm, n, sr, &ref_n_vq, &ref_t_audio);
        free(pcm);
        if (!ref_codes || ref_n_vq <= 0 || ref_t_audio <= 0) {
            free(ref_codes);
            fprintf(stderr, "crispasr[moss-tts-local]: failed to set reference voice from '%s'\n", path);
            return -1;
        }

        moss_tts_local_synth_params p = moss_tts_local_synth_default_params();
        p.ref_codes = ref_codes;
        p.ref_n_vq = ref_n_vq;
        p.ref_t_audio = ref_t_audio;

        auto* replacement = static_cast<moss_tts_local_synth_params*>(std::malloc(sizeof(moss_tts_local_synth_params)));
        if (!replacement) {
            free(ref_codes);
            return -1;
        }
        *replacement = p;
        if (s->moss_tts_local_params) {
            std::free(const_cast<int32_t*>(s->moss_tts_local_params->ref_codes));
            std::free(s->moss_tts_local_params);
        }
        s->moss_tts_local_params = replacement;
        return 0;
    }
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        if (!ends_with_wav(path)) {
            // Pre-baked voice reference GGUF.
            return tada_load_prompt(s->tada_ctx, path);
        }
        // #201: on-the-fly clone from a reference WAV + its transcript — the
        // in-memory equivalent of the CLI --make-ref pipeline (no temp GGUF).
        // Opt-in, default OFF: without CRISPASR_TADA_WAV_CLONE=1 the historical
        // -2 reject of a .wav is preserved, so default behaviour is unchanged
        // until the decoded-output roundtrip has validated this path (#201).
        if (const char* g = crispasr_env::get("CRISPASR_TADA_WAV_CLONE"); !g || atoi(g) == 0) {
            fprintf(stderr, "crispasr: tada .wav voice cloning is opt-in — set CRISPASR_TADA_WAV_CLONE=1 "
                            "to enable (experimental; validate the output before relying on it)\n");
            return -2;
        }
        if (!ref_text_or_null || !ref_text_or_null[0]) {
            fprintf(stderr, "crispasr: tada .wav voice cloning requires the reference transcript "
                            "(pass it as ref_text)\n");
            return -2;
        }
        auto file_exists = [](const std::string& p) -> bool {
            if (p.empty())
                return false;
            FILE* f = fopen(p.c_str(), "rb");
            if (f) {
                fclose(f);
                return true;
            }
            return false;
        };
        std::string model_dir;
        {
            auto sep = s->model_path.find_last_of("/\\");
            model_dir = (sep == std::string::npos) ? std::string(".") : s->model_path.substr(0, sep);
        }
        const std::string cache = crispasr_cache::dir();
        auto resolve = [&](const std::string& configured, const std::string& fname) -> std::string {
            if (file_exists(configured))
                return configured;
            std::string local = model_dir + "/" + fname;
            if (file_exists(local))
                return local;
            std::string cached = cache + "/" + fname;
            if (file_exists(cached))
                return cached;
            return std::string();
        };
        const std::string enc = resolve(s->tada_makeref_encoder, "tada-encoder-f16.gguf");
        const std::string lang = s->source_language.empty() ? std::string("en") : s->source_language;
        std::string ali = resolve(s->tada_makeref_aligner, "tada-aligner-" + lang + ".gguf");
        if (ali.empty() && lang != "en")
            ali = resolve(s->tada_makeref_aligner, "tada-aligner-en.gguf");
        if (enc.empty() || ali.empty()) {
            fprintf(stderr, "crispasr: tada .wav cloning needs the encoder + aligner GGUFs — place "
                            "tada-encoder-f16.gguf + tada-aligner-<lang>.gguf next to the model or in the cache "
                            "dir, or set them via crispasr_session_tada_set_makeref_models()\n");
            return -3;
        }
        // Decode the reference WAV straight to 24 kHz mono (the encoder's rate).
        float* pcm = nullptr;
        int n = 0, sr = 0;
        if (crispasr_audio_load_at_rate(path, 24000, &pcm, &n, &sr) != 0 || !pcm || n <= 0) {
            fprintf(stderr, "crispasr: tada .wav cloning: failed to decode '%s'\n", path);
            if (pcm)
                free(pcm);
            return -1;
        }
        int rc = tada_make_ref_from_pcm(s->tada_ctx, enc.c_str(), ali.c_str(), pcm, n, ref_text_or_null);
        free(pcm);
        return rc;
    }
#endif
#ifdef CA_HAVE_KOKORO
    if (s->kokoro_ctx) {
        // Kokoro voicepacks are GGUF only; .wav reference audio is not
        // a thing for this backend. ref_text_or_null is ignored.
        return kokoro_load_voice_pack(s->kokoro_ctx, path);
    }
#endif
#ifdef CA_HAVE_SPEECHT5
    if (s->speecht5_ctx) {
        // SpeechT5 needs a 512-d x-vector (raw float32 .bin file).
        if (ends_with_wav(path))
            return -2;
        FILE* f = fopen(path, "rb");
        if (!f)
            return -1;
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        int n = (int)(sz / sizeof(float));
        s->speecht5_speaker.resize(n);
        size_t rd = fread(s->speecht5_speaker.data(), sizeof(float), n, f);
        fclose(f);
        if ((int)rd != n)
            return -1;
        return speecht5_tts_set_speaker(s->speecht5_ctx, s->speecht5_speaker.data(), n);
    }
#endif
#ifdef CA_HAVE_INDEXTTS
    if (s->indextts_ctx) {
        // indextts clones from a reference clip. Decode directly to 24 kHz
        // (the encoder's native rate) — avoids the lossy 16k→24k resample.
        // ref_text is unused — indextts conditions on audio, not a transcript.
        if (!ends_with_wav(path))
            return -2;
        float* pcm = nullptr;
        int input_sr = crispasr_session_input_sample_rate(s);
        int n = 0, sr = 0;
        if (crispasr_audio_load_at_rate(path, input_sr, &pcm, &n, &sr) != 0 || !pcm || n <= 0) {
            if (pcm)
                free(pcm);
            return -1;
        }
        s->indextts_ref_pcm.assign(pcm, pcm + n);
        free(pcm);
        return s->indextts_ref_pcm.empty() ? -1 : 0;
    }
#endif
#ifdef CA_HAVE_F5TTS
    if (s->f5tts_ctx) {
        // F5-TTS clones from a reference WAV + its transcript. Load it
        // directly at the MODEL's mel rate — 24 kHz for F5-TTS (Vocos), 16 kHz
        // for Raon-OpenTTS (#387, sbhifigan16k) — as the CLI adapter does. A
        // hard-coded 24 kHz fed Raon a reference its mel front-end read as
        // 1.5x longer and lower (tests/test-f5-session-voice-rate-live.sh).
        if (!ends_with_wav(path))
            return -2;
        float* pcm = nullptr;
        int input_sr = crispasr_session_input_sample_rate(s);
        int n = 0, sr = 0;
        if (crispasr_audio_load_at_rate(path, input_sr, &pcm, &n, &sr) != 0 || !pcm || n <= 0) {
            if (pcm)
                free(pcm);
            return -1;
        }
        // RMS normalize to 0.1
        float rms = 0;
        for (int i = 0; i < n; i++)
            rms += pcm[i] * pcm[i];
        rms = sqrtf(rms / (float)n);
        if (rms < 0.1f && rms > 1e-10f) {
            float s2 = 0.1f / rms;
            for (int i = 0; i < n; i++)
                pcm[i] *= s2;
        }
        const char* rt = ref_text_or_null ? ref_text_or_null : "";
        int rc = f5_tts_set_reference(s->f5tts_ctx, pcm, n, rt);
        free(pcm);
        return (rc == 0) ? 0 : -1;
    }
#endif
#ifdef CA_HAVE_VOXCPM2
    if (s->voxcpm2_ctx) {
        // VoxCPM2 zero-shot voice cloning: stash a 16 kHz mono reference
        // clip (exactly what voxcpm2_synthesize_clone wants, so no
        // resample) for the next synthesize. ref_text is unused.
        if (!ends_with_wav(path))
            return -2;
        float* pcm = nullptr;
        int n = 0, sr = 0;
        if (crispasr_audio_load(path, &pcm, &n, &sr) != 0 || !pcm || n <= 0) {
            if (pcm)
                free(pcm);
            return -1;
        }
        s->voxcpm2_ref_pcm.assign(pcm, pcm + n);
        free(pcm);
        return s->voxcpm2_ref_pcm.empty() ? -1 : 0;
    }
#endif
#ifdef CA_HAVE_POCKET
    if (s->pocket_tts_ctx) {
        if (ends_with_safetensors(path))
            return pocket_tts_load_voice_embedding(s->pocket_tts_ctx, path);
        // Pocket TTS (Mimi encoder) expects 24 kHz. Load directly at that
        // rate — avoids the lossy 16k→24k double-resample.
        if (!ends_with_wav(path))
            return -2;
        float* pcm = nullptr;
        int input_sr = crispasr_session_input_sample_rate(s);
        int n = 0, sr = 0;
        if (crispasr_audio_load_at_rate(path, input_sr, &pcm, &n, &sr) != 0 || !pcm || n <= 0) {
            if (pcm)
                free(pcm);
            return -1;
        }
        int rc = pocket_tts_set_voice(s->pocket_tts_ctx, pcm, n);
        free(pcm);
        return rc;
    }
#endif
#ifdef CA_HAVE_POKKA
    if (s->pokka_tts_ctx) {
        // A *.wav is a cloning reference (Mimi encoder, 24 kHz); anything else is a built-in preset id,
        // a language ("en") or a variety ("en-GB"), resolved by the runtime like upstream's voices.json.
        if (!ends_with_wav(path))
            return pokka_tts_set_voice(s->pokka_tts_ctx, path, nullptr);
        float* pcm = nullptr;
        int n = 0, sr = 0;
        if (crispasr_audio_load_at_rate(path, 24000, &pcm, &n, &sr) != 0 || !pcm || n <= 0) {
            if (pcm)
                free(pcm);
            return -1;
        }
        int rc = pokka_tts_set_voice_pcm(s->pokka_tts_ctx, pcm, n);
        free(pcm);
        return rc;
    }
#endif
#ifdef CA_HAVE_OUTETTS
    if (s->outetts_ctx) {
        // OuteTTS speaker profiles are JSON files (not WAV).
        return outetts_load_speaker(s->outetts_ctx, path);
    }
#endif
    return -3;
}

// #201: configure the TADA encoder + aligner GGUF paths used for on-the-fly
// voice cloning (crispasr_session_set_voice with a `.wav` + ref_text). Either
// path may be NULL/empty to clear it and fall back to auto-resolution (next to
// the model, then the cache dir). The aligner is language-specific
// (tada-aligner-<lang>.gguf) — match it to the reference audio's language.
// Returns 0 on success, -1 if the session is invalid or has no TADA backend.
CA_EXPORT int crispasr_session_tada_set_makeref_models(crispasr_session* s, const char* encoder_gguf,
                                                       const char* aligner_gguf) {
    if (!s)
        return -1;
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        s->tada_makeref_encoder = encoder_gguf ? encoder_gguf : "";
        s->tada_makeref_aligner = aligner_gguf ? aligner_gguf : "";
        return 0;
    }
#endif
    (void)encoder_gguf;
    (void)aligner_gguf;
    return -1;
}

// Select a fixed/preset speaker by NAME for backends that bake speakers
// into the GGUF (orpheus + qwen3-tts CustomVoice today).
//
// For orpheus, canonical names are "tara"/"leo"/"leah" etc. for the
// canopylabs English finetune; "Anton"/"Sophie" etc. for the
// SebastianBodza/Kartoffel_Orpheus DE finetunes. For qwen3-tts
// CustomVoice the names are the 9 baked speakers (vivian, aiden,
// dylan, eric, ono_anna, ryan, serena, sohee, uncle_fu). Enumerate
// at runtime via crispasr_session_n_speakers /
// crispasr_session_get_speaker_name.
//
// Returns 0 on success, -1 if the session isn't valid, -2 if the name
// is unknown for the active backend, -3 if the active backend has no
// preset-speaker contract.
// #316: drive the acoustic model with these phonemes, skipping the G2P.
// Empty string clears it. Returns 0, -1 on a bad session, or -2 when the active
// backend has no phonemes-in entry point (kokoro and piper do) — a soft no-op
CA_EXPORT void crispasr_session_set_tts_pad_silence_ms(crispasr_session* s, int ms) {
    if (s) {
        s->tts_pad_silence_ms = ms;
    }
}

CA_EXPORT int crispasr_session_set_tts_phonemes(crispasr_session* s, const char* phonemes) {
    if (!s)
        return -1;
    s->tts_phonemes = phonemes ? phonemes : "";
    if (s->tts_phonemes.empty())
        return 0;
    return (s->backend == "kokoro" || s->backend == "piper") ? 0 : -2;
}

CA_EXPORT int crispasr_session_set_speaker_name(crispasr_session* s, const char* name) {
    if (!s || !name)
        return -1;
#ifdef CA_HAVE_SUPERTONIC
    if (s->supertonic_ctx) {
        return supertonic_set_voice(s->supertonic_ctx, name);
    }
#endif
#ifdef CA_HAVE_ORPHEUS
    if (s->orpheus_ctx) {
        return orpheus_set_speaker_by_name(s->orpheus_ctx, name);
    }
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx && qwen3_tts_is_custom_voice(s->qwen3_tts_ctx)) {
        int rc = qwen3_tts_set_speaker_by_name(s->qwen3_tts_ctx, name);
        if (rc == 0)
            s->qwen3_tts_voice_loaded = true;
        return rc;
    }
#endif
#ifdef CA_HAVE_PIPER
    if (s->piper_ctx)
        return piper_tts_set_speaker_by_name(s->piper_ctx, name);
#endif
#ifdef CA_HAVE_TINY_VOCA
    if (s->tiny_voca_ctx)
        return tiny_voca_set_speaker_by_name(s->tiny_voca_ctx, name);
#endif
    return -3;
}

// Select a speaker by integer index for multi-speaker TTS backends
// (melotts, piper, fastpitch). Index is 0-based; valid range is
// [0, crispasr_session_n_speakers() - 1].
//
// Returns 0 on success, -1 if the session isn't valid, -2 if the id
// is out of range, -3 if the active backend has no integer-speaker
// contract.
CA_EXPORT int crispasr_session_set_speaker_id(crispasr_session* s, int id) {
    if (!s)
        return -1;
    if (id < 0)
        return -2;
#ifdef CA_HAVE_MELOTTS
    if (s->melotts_ctx) {
        if (id >= melotts_num_speakers(s->melotts_ctx))
            return -2;
        melotts_set_speaker_id(s->melotts_ctx, id);
        return 0;
    }
#endif
#ifdef CA_HAVE_PIPER
    if (s->piper_ctx) {
        if (id >= piper_tts_num_speakers(s->piper_ctx))
            return -2;
        piper_tts_set_speaker_id(s->piper_ctx, id);
        return 0;
    }
#endif
#ifdef CA_HAVE_FASTPITCH
    if (s->fastpitch_ctx) {
        if (id >= fastpitch_tts_n_speakers(s->fastpitch_ctx))
            return -2;
        fastpitch_tts_set_speaker(s->fastpitch_ctx, id);
        return 0;
    }
#endif
#ifdef CA_HAVE_TINY_VOCA
    if (s->tiny_voca_ctx) {
        if (id >= tiny_voca_n_speakers(s->tiny_voca_ctx))
            return -2;
        return tiny_voca_set_speaker_id(s->tiny_voca_ctx, id);
    }
#endif
    return -3;
}

// Number of fixed/preset speakers baked into the active backend's GGUF.
// Returns 0 if the backend has no preset speakers (or isn't loaded).
CA_EXPORT int crispasr_session_n_speakers(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_SUPERTONIC
    if (s->supertonic_ctx)
        return supertonic_n_speakers(s->supertonic_ctx);
#endif
#ifdef CA_HAVE_ORPHEUS
    if (s->orpheus_ctx)
        return orpheus_n_speakers(s->orpheus_ctx);
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx && qwen3_tts_is_custom_voice(s->qwen3_tts_ctx))
        return qwen3_tts_n_speakers(s->qwen3_tts_ctx);
#endif
#ifdef CA_HAVE_MELOTTS
    if (s->melotts_ctx)
        return melotts_num_speakers(s->melotts_ctx);
#endif
#ifdef CA_HAVE_PIPER
    if (s->piper_ctx)
        return piper_tts_num_speakers(s->piper_ctx);
#endif
#ifdef CA_HAVE_FASTPITCH
    if (s->fastpitch_ctx)
        return fastpitch_tts_n_speakers(s->fastpitch_ctx);
#endif
#ifdef CA_HAVE_TINY_VOCA
    if (s->tiny_voca_ctx)
        return tiny_voca_n_speakers(s->tiny_voca_ctx);
#endif
    return 0;
}

// Returns the i-th preset speaker name (0-indexed). Buffer is owned by
// the session; do not free. Returns nullptr for out-of-range indices
// or backends without preset speakers.
CA_EXPORT const char* crispasr_session_get_speaker_name(crispasr_session* s, int i) {
    if (!s || i < 0)
        return nullptr;
#ifdef CA_HAVE_SUPERTONIC
    if (s->supertonic_ctx)
        return supertonic_get_speaker_name(s->supertonic_ctx, i);
#endif
#ifdef CA_HAVE_ORPHEUS
    if (s->orpheus_ctx)
        return orpheus_get_speaker_name(s->orpheus_ctx, i);
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx && qwen3_tts_is_custom_voice(s->qwen3_tts_ctx))
        return qwen3_tts_get_speaker_name(s->qwen3_tts_ctx, i);
#endif
#ifdef CA_HAVE_PIPER
    if (s->piper_ctx)
        return piper_tts_get_speaker_name(s->piper_ctx, i);
#endif
#ifdef CA_HAVE_TINY_VOCA
    if (s->tiny_voca_ctx)
        return tiny_voca_speaker_name(s->tiny_voca_ctx, i);
#endif
    return nullptr;
}

// Set the voice description / style instruct for instruct-capable TTS
// backends: qwen3-tts VoiceDesign, parler-tts, omnivoice, bt2-tts. Required
// before crispasr_session_synthesize when the loaded backend is VoiceDesign.
//
// ⚠ The contract differs by backend. qwen3-tts, parler, bt2-tts and moss-tts take free
// natural-language prose; **omnivoice takes a closed 48-item vocabulary**
// ("male", "elderly", "british accent", "河南话", …, comma-separated, at most
// one per category) and REJECTS anything else, because the string reaches its
// prompt literally. See docs/tts.md.
//
// Returns 0 on success, -1 on invalid args, -2 if the backend rejected the
// value (omnivoice: unsupported item / category conflict; the reason is
// printed to stderr), -3 if the active backend has no instruct contract.
CA_EXPORT int crispasr_session_set_instruct(crispasr_session* s, const char* instruct) {
    if (!s || !instruct)
        return -1;
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx && qwen3_tts_is_voice_design(s->qwen3_tts_ctx)) {
        int rc = qwen3_tts_set_instruct(s->qwen3_tts_ctx, instruct);
        if (rc == 0)
            s->qwen3_tts_voice_loaded = true;
        return rc;
    }
#endif
#ifdef CA_HAVE_PARLER_TTS
    if (s->parler_tts_ctx) {
        s->parler_description = instruct;
        return parler_tts_set_description(s->parler_tts_ctx, instruct);
    }
#endif
#ifdef CA_HAVE_OMNIVOICE
    // #13273, and the THIRD backend to be missing from a session-ABI dispatch
    // for the same reason: this ABI reimplements each backend inline instead of
    // calling the CLI adapter, so omnivoice voice design was unreachable from
    // bindings, Flutter and Android — `set_instruct` simply returned -3 as if
    // the backend had no instruct contract at all. It has one; it is just a
    // CLOSED 48-item vocabulary rather than free prose (see
    // core/omnivoice_instruct.h), so an unsupported item comes back -2 with the
    // reason on stderr rather than being silently ignored.
    if (s->omnivoice_ctx)
        return omnivoice_set_instruct(s->omnivoice_ctx, instruct);
#endif
#ifdef CA_HAVE_BT2_TTS
    // Free prose, held on the session because the backend takes it per call.
    if (s->bt2_ctx) {
        s->bt2_instruct = instruct;
        return 0;
    }
#endif
#ifdef CA_HAVE_MOSS_TTS
    if (s->moss_tts_ctx) {
        s->moss_tts_instruct = instruct;
        return 0;
    }
#endif
    return -3;
}

// Variant detection for the qwen3-tts backend. Returns 0/1; 0 also
// covers "active backend isn't qwen3-tts". Lets wrappers branch on
// which voice-prompt API to call (`set_voice` vs `set_speaker_name`
// vs `set_instruct`) without parsing GGUF metadata themselves.
CA_EXPORT int crispasr_session_is_custom_voice(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx)
        return qwen3_tts_is_custom_voice(s->qwen3_tts_ctx);
#endif
    return 0;
}

CA_EXPORT int crispasr_session_is_voice_design(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx)
        return qwen3_tts_is_voice_design(s->qwen3_tts_ctx);
#endif
    return 0;
}

// Raw synthesis — no watermark. Used internally; the public API wraps this
// and applies the watermark automatically.
#ifdef CA_HAVE_COSYVOICE3
static bool crispasr_session_ensure_cosyvoice3_cloning_models(crispasr_session* s) {
    std::lock_guard<std::mutex> lock(s->cosyvoice3_cloning_mutex);
    if (s->cosyvoice3_cloning_models_loaded)
        return true;
    if (s->cosyvoice3_camp_path.empty() || s->cosyvoice3_s3tok_path.empty()) {
        s->last_synth_error =
            "cosyvoice3 WAV cloning requires cosyvoice3-campplus-f16.gguf and cosyvoice3-s3tok-f16.gguf";
        return false;
    }
    if (cosyvoice3_tts_init_campplus_from_file(s->cosyvoice3_ctx, s->cosyvoice3_camp_path.c_str()) != 0 ||
        cosyvoice3_tts_init_s3tok_from_file(s->cosyvoice3_ctx, s->cosyvoice3_s3tok_path.c_str()) != 0) {
        s->last_synth_error = "failed to load CosyVoice3 WAV-cloning companions";
        return false;
    }
    s->cosyvoice3_cloning_models_loaded = true;
    return true;
}
#endif

static float* crispasr_session_synthesize_raw_impl(crispasr_session* s, const char* text, int* out_n_samples) {
    if (out_n_samples)
        *out_n_samples = 0;
    if (!s || !text)
        return nullptr;
    s->last_synth_error.clear();
#ifdef CA_HAVE_COSYVOICE3
    if (s->cosyvoice3_ctx) {
        // Voice is a bank name (default zero_shot) unless set_voice supplied a
        // *.wav path, in which case clone from it (needs cosyvoice3_ref_text).
        // Output is already malloc'd float32 @ 24 kHz mono — the C API contract.
        const std::string& v = s->cosyvoice3_voice;
        const bool is_wav =
            v.size() >= 4 && (v.compare(v.size() - 4, 4, ".wav") == 0 || v.compare(v.size() - 4, 4, ".WAV") == 0);
        if (is_wav && !crispasr_session_ensure_cosyvoice3_cloning_models(s))
            return nullptr;
        // #304/#329 cross-lingual. The session ABI reimplements each backend's
        // synthesize inline rather than calling the CLI adapter, so the adapter's
        // language wiring never reached bindings / server / Flutter — a
        // cosyvoice3 clone from those surfaces ignored the requested language
        // outright and always came out with the reference's accent.
        //
        // Output language: target_language → source_language, the same fallback
        // every other TTS backend here uses. Reference-clip language: the
        // dedicated setter, else source_language *when target_language is set* —
        // at that point target is already serving as the output language, so
        // source carries the CLI's `-sl` meaning with no ambiguity.
        {
            const std::string out_lang = !s->target_language.empty() ? s->target_language : s->source_language;
            cosyvoice3_tts_set_target_language(s->cosyvoice3_ctx, out_lang.c_str());
            const std::string ref_lang = !s->tts_reference_language.empty() ? s->tts_reference_language
                                         : !s->target_language.empty()      ? s->source_language
                                                                            : std::string();
            cosyvoice3_tts_set_reference_language(s->cosyvoice3_ctx, ref_lang.c_str());
        }
        int n = 0;
        float* pcm = is_wav ? cosyvoice3_tts_synth_from_wav(s->cosyvoice3_ctx, text, v.c_str(),
                                                            s->cosyvoice3_ref_text.c_str(), &n)
                            : cosyvoice3_tts_synth(s->cosyvoice3_ctx, text, v.empty() ? nullptr : v.c_str(), &n);
        if (!pcm || n <= 0) {
            if (pcm)
                free(pcm);
            return nullptr;
        }
        if (out_n_samples)
            *out_n_samples = n;
        return pcm;
    }
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_ctx) {
        return vibevoice_synthesize(s->vibevoice_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_KUGELAUDIO
    if (s->kugelaudio_ctx) {
        return kugelaudio_synthesize(s->kugelaudio_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_ZONOS
    if (s->zonos_ctx) {
        // Output language: target_language (intuitive for TTS) → source_language
        // (mirror of the CLI -l flag). zonos takes an eSpeak code directly.
        const std::string tts_lang = !s->target_language.empty() ? s->target_language : s->source_language;
        if (!tts_lang.empty() && tts_lang != "auto")
            zonos_tts_set_language(s->zonos_ctx, tts_lang.c_str());
        return zonos_tts_synthesize(s->zonos_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx) {
        // Pre-flight: surface a clear error when the Base model is used
        // without a voice reference — qwen3_tts_synthesize_codes prints
        // to stderr (invisible on Android) and returns nullptr, which the
        // Dart side can only report as a generic "no audio produced".
        if (!s->qwen3_tts_voice_loaded) {
            const bool is_cv = qwen3_tts_is_custom_voice(s->qwen3_tts_ctx);
            const bool is_vd = qwen3_tts_is_voice_design(s->qwen3_tts_ctx);
            if (!is_cv && !is_vd) {
                s->last_synth_error = "qwen3-tts Base requires a voice — "
                                      "select a voice pack or reference WAV in the voice picker";
                return nullptr;
            }
        }
        // Output language: target_language → source_language. qwen3-tts keys
        // its codec_language_names table by English name ("German", ...).
        {
            const std::string tts_lang = !s->target_language.empty() ? s->target_language : s->source_language;
            qwen3_tts_set_language(s->qwen3_tts_ctx, -1); // not the language of the call before
            if (!tts_lang.empty() && tts_lang != "auto")
                qwen3_tts_set_language_by_name(s->qwen3_tts_ctx, ca_iso_to_english_lang(tts_lang).c_str());
        }
        float* pcm = qwen3_tts_synthesize(s->qwen3_tts_ctx, text, out_n_samples);
        if (!pcm && s->last_synth_error.empty()) {
            s->last_synth_error = "qwen3-tts synthesis failed — "
                                  "try q8_0 quantisation or a different model variant";
        }
        return pcm;
    }
#endif
#ifdef CA_HAVE_MOSS_TTS
    if (s->moss_tts_ctx) {
        moss_tts_synth_params p = moss_tts_model_synth_params(s->moss_tts_ctx);
        if (s->tts_min_speech_tokens >= 0)
            p.min_audio_frames = s->tts_min_speech_tokens;
        const std::string tts_lang = !s->target_language.empty() ? s->target_language : s->source_language;
        std::string lang_en;
        if (!tts_lang.empty() && tts_lang != "auto" && !moss_tts_is_voice_generator(s->moss_tts_ctx)) {
            lang_en = ca_iso_to_english_lang(tts_lang);
            p.language = lang_en.c_str();
        }
        if (!s->moss_tts_instruct.empty())
            p.instruction = s->moss_tts_instruct.c_str();
        float* pcm = moss_tts_synthesize(s->moss_tts_ctx, text, &p, out_n_samples);
        if (!pcm && s->last_synth_error.empty()) {
            s->last_synth_error = "moss-tts synthesis failed — ensure the companion codec GGUF is loaded "
                                  "(crispasr_session_set_codec_path)";
        }
        return pcm;
    }
#endif
#ifdef CA_HAVE_MIOTTS
    if (s->miotts_ctx) {
        int n = 0;
        float* pcm = miotts_synthesize(s->miotts_ctx, text, &n);
        if (out_n_samples)
            *out_n_samples = n;
        return pcm;
    }
#endif
#ifdef CA_HAVE_ZONOS3
    if (s->zonos3_ctx) {
        int n = 0;
        float* pcm = zonos3_tts_synthesize(s->zonos3_ctx, text, &n);
        if (out_n_samples)
            *out_n_samples = n;
        return pcm;
    }
#endif
#ifdef CA_HAVE_ARKTTS
    if (s->arktts_ctx) {
        if (s->max_new_tokens > 0)
            arktts_set_max_new_tokens(s->arktts_ctx, s->max_new_tokens);
        int n = 0;
        float* pcm = arktts_synthesize(s->arktts_ctx, text, &n);
        if (out_n_samples)
            *out_n_samples = n;
        return pcm;
    }
#endif
#ifdef CA_HAVE_CONFUCIUS4_TTS
#ifdef CA_HAVE_BT2_TTS
    if (s->bt2_ctx) {
        int n = 0;
        // Reference and instruction are independent request parameters. Pass
        // both together for Voice Direction, retaining plain/clone/design.
        float* pcm = breeze_tts_2_synthesize_instructed(
            s->bt2_ctx, text, s->bt2_instruct.c_str(), s->bt2_ref_pcm.empty() ? nullptr : s->bt2_ref_pcm.data(),
            (int)s->bt2_ref_pcm.size(), s->bt2_ref_pcm.empty() ? nullptr : s->bt2_ref_text.c_str(), s->bt2_cfg_scale,
            &n);
        if (pcm && out_n_samples) {
            *out_n_samples = n;
        }
        return pcm;
    }
#endif
    if (s->confucius4_ctx) {
        // ISO lang code drives the LANGUAGE_TOKEN_MAP prompt; "auto" must not
        // leak into it (mirrors the CLI adapter).
        std::string tts_lang = !s->target_language.empty() ? s->target_language : s->source_language;
        if (tts_lang.empty() || tts_lang == "auto")
            tts_lang = "en";
        int n = 0;
        float* pcm = confucius4_tts_synthesize(s->confucius4_ctx, text, tts_lang.c_str(), &n);
        if (!pcm)
            s->last_synth_error = "confucius4-tts synthesis failed; it needs a reference recording as its voice";
        if (out_n_samples)
            *out_n_samples = n;
        return pcm;
    }
#endif
#ifdef CA_HAVE_MOSS_TTS_LOCAL
    if (s->moss_tts_local_ctx) {
        moss_tts_local_synth_params p =
            s->moss_tts_local_params ? *s->moss_tts_local_params : moss_tts_local_synth_default_params();
        if (s->tts_min_speech_tokens >= 0)
            p.min_audio_frames = s->tts_min_speech_tokens;
        const std::string tts_lang = !s->target_language.empty() ? s->target_language : s->source_language;
        std::string lang_en;
        if (!tts_lang.empty() && tts_lang != "auto") {
            lang_en = ca_iso_to_english_lang(tts_lang);
            p.language = lang_en.c_str();
        }
        float* pcm = moss_tts_local_synthesize(s->moss_tts_local_ctx, text, &p, out_n_samples);
        if (!pcm && s->last_synth_error.empty()) {
            s->last_synth_error = "moss-tts-local synthesis failed — ensure the companion codec GGUF is loaded "
                                  "(crispasr_session_set_codec_path)";
        }
        return pcm;
    }
#endif
#ifdef CA_HAVE_OMNIVOICE
    if (s->omnivoice_ctx) {
        // #13273, and it is #329's bug one backend over: this session ABI
        // reimplements each backend's synthesize inline instead of calling the
        // CLI adapter, so the adapter's language wiring never reached bindings,
        // Flutter or Android — omnivoice there ignored the requested language
        // outright. Output language: target_language → source_language, the
        // same fallback every other TTS backend in this function uses.
        // Unrecognized values are the runtime's business (it warns and falls
        // back to language-agnostic), so the -2 return is not an error here.
        {
            const std::string out_lang = !s->target_language.empty() ? s->target_language : s->source_language;
            omnivoice_set_language(s->omnivoice_ctx, out_lang.c_str());
        }
        float* pcm = omnivoice_synthesize(s->omnivoice_ctx, text, out_n_samples);
        if (!pcm && s->last_synth_error.empty()) {
            s->last_synth_error = "omnivoice synthesis failed — "
                                  "audio tokenizer may not be loaded";
        }
        return pcm;
    }
#endif
#ifdef CA_HAVE_ORPHEUS
    if (s->orpheus_ctx) {
        if (!s->orpheus_codec_loaded) {
            s->last_synth_error = "orpheus requires the SNAC codec — "
                                  "download the codec companion model";
            return nullptr;
        }
        return orpheus_synthesize(s->orpheus_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_KOKORO
    if (s->kokoro_ctx) {
        // Output language: target_language → source_language. kokoro takes an
        // eSpeak language code directly (e.g. "de", "en-us").
        const std::string tts_lang = !s->target_language.empty() ? s->target_language : s->source_language;
        if (!tts_lang.empty() && tts_lang != "auto")
            kokoro_set_language(s->kokoro_ctx, tts_lang.c_str());
        float* pcm = s->tts_phonemes.empty()
                         ? kokoro_synthesize(s->kokoro_ctx, text, out_n_samples)
                         : kokoro_synthesize_phonemes(s->kokoro_ctx, s->tts_phonemes.c_str(), out_n_samples);
        if (!pcm && s->last_synth_error.empty()) {
            s->last_synth_error = "kokoro synthesis failed — "
                                  "this is usually because the built-in phonemizer could not "
                                  "process the text (check that a voice pack is loaded)";
        }
        return pcm;
    }
#endif
#ifdef CA_HAVE_VOXTRAL_TTS
    if (s->voxtral_tts_ctx) {
        voxtral_tts_set_language(s->voxtral_tts_ctx, s->source_language.c_str());
        const char* voice = s->voxtral_tts_voice.empty() ? nullptr : s->voxtral_tts_voice.c_str();
        float* pcm = voxtral_tts_synthesize(s->voxtral_tts_ctx, text, voice, out_n_samples);
        if (!pcm && s->last_synth_error.empty() && voxtral_tts_last_error(s->voxtral_tts_ctx)) {
            s->last_synth_error =
                std::string("voxtral-tts synthesis failed — ") + voxtral_tts_last_error(s->voxtral_tts_ctx);
        } else if (!pcm && s->last_synth_error.empty()) {
            s->last_synth_error = "voxtral-tts synthesis failed — the GGUF may be missing "
                                  "codec.semantic_cb.weight (re-download or set "
                                  "CRISPASR_VOXTRAL_TTS_SEMANTIC_CB)";
        }
        return pcm;
    }
#endif
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx) {
        const std::string output_lang = !s->target_language.empty() ? s->target_language : s->source_language;
        chatterbox_set_language((chatterbox_context*)s->chatterbox_ctx,
                                (!output_lang.empty() && output_lang != "auto") ? output_lang.c_str() : nullptr);
        if (!s->chatterbox_cfg_explicit && core_tts_lang::is_cross_lingual(output_lang, s->tts_reference_language)) {
            chatterbox_set_cfg_weight((chatterbox_context*)s->chatterbox_ctx, 0.0f);
        } else if (!s->chatterbox_cfg_explicit) {
            // Sessions are persistent: restore the upstream default after a
            // prior cross-lingual request.
            chatterbox_set_cfg_weight((chatterbox_context*)s->chatterbox_ctx, 0.5f);
        }
        return chatterbox_synthesize(s->chatterbox_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_BANANAMIND_TTS
    if (s->bananamind_tts_ctx) {
        float* pcm = nullptr;
        int sr = 0;
        int n = bananamind_tts_synthesize(s->bananamind_tts_ctx, text, &pcm, &sr);
        if (n > 0 && pcm) {
            *out_n_samples = n;
            return pcm;
        }
        return nullptr;
    }
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        return tada_synthesize(s->tada_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_LFM2_AUDIO
    if (s->lfm2_audio_ctx) {
        // Mirrors the CLI adapter. The language only matters for the Japanese model.
        const bool lang_set = !s->source_language.empty() && s->source_language != "auto";
        lfm2_audio_set_seed(s->lfm2_audio_ctx, s->seed);
        return lfm2_audio_synthesize(s->lfm2_audio_ctx, text, lang_set ? s->source_language.c_str() : nullptr,
                                     out_n_samples);
    }
#endif
#ifdef CA_HAVE_LFM3_AUDIO
    if (s->lfm3_audio_ctx) {
        // Mirrors the CLI adapter: the sticky source language picks the TTS
        // language; the model card's sampling settings; female voice.
        lfm3_audio_tts_params tp = lfm3_audio_tts_default_params();
        const bool lang_set = !s->source_language.empty() && s->source_language != "auto";
        tp.language = lang_set ? s->source_language.c_str() : nullptr;
        return lfm3_audio_synthesize(s->lfm3_audio_ctx, text, tp, out_n_samples);
    }
#endif
#ifdef CA_HAVE_MINI_OMNI2
    if (s->mini_omni2_ctx) {
        return mini_omni2_synthesize(s->mini_omni2_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_CSM
    if (s->csm_tts_ctx) {
        // CSM emits 24 kHz mono float — same convention as the other TTS
        // backends; PCM is malloc'd and freed via crispasr_pcm_free.
        return csm_tts_synthesize(s->csm_tts_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_DIA
    if (s->dia_tts_ctx) {
        // Dia emits 44.1 kHz mono float (DAC codec); PCM is malloc'd and freed
        // via crispasr_pcm_free, same as the other TTS backends.
        return dia_tts_synthesize(s->dia_tts_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_FIREREDTTS3
    if (s->fireredtts3_ctx) {
        // An unknown one leaves the language of the voice prompt.
        fireredtts3_tts_set_language(s->fireredtts3_ctx,
                                     (!s->target_language.empty() ? s->target_language : s->source_language).c_str());
        return fireredtts3_tts_synthesize(s->fireredtts3_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_DOTS_TTS
    if (s->dots_tts_ctx) {
        return dots_tts_synthesize(s->dots_tts_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_POCKET
    if (s->pocket_tts_ctx) {
        return pocket_tts_synthesize(s->pocket_tts_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_POKKA
    if (s->pokka_tts_ctx) {
        // Output language: target_language -> source_language (as zonos / qwen3-tts); a regional tag such as
        // "en-GB" carries the variety, which pokka_tts_synthesize splits itself. Chunking / pauses / fades
        // happen inside the library, identical to the CLI path.
        const std::string tts_lang = !s->target_language.empty() ? s->target_language : s->source_language;
        const char* lang = tts_lang.empty() ? "en" : tts_lang.c_str(); // "auto": detected from the text
        return pokka_tts_synthesize(s->pokka_tts_ctx, text, lang, nullptr, out_n_samples);
    }
#endif
#ifdef CA_HAVE_FASTPITCH
    if (s->fastpitch_ctx) {
        // FastPitch emits 22050 Hz mono float; deterministic (no sampling).
        float* pcm = nullptr;
        int sr = 0;
        int n = fastpitch_tts_synthesize(s->fastpitch_ctx, text, &pcm, &sr);
        if (n <= 0 || !pcm)
            return nullptr;
        if (out_n_samples)
            *out_n_samples = n;
        return pcm;
    }
#endif
#ifdef CRISPASR_HAVE_MMS_GRC
    if (s->mms_grc_ctx)
        return mms_grc_synthesize(s->mms_grc_ctx, text, out_n_samples);
#endif
#ifdef CA_HAVE_TINY_VOCA
    if (s->tiny_voca_ctx) {
        // Tiny-Voca emits 24 kHz mono float; noise is seeded (deterministic per seed).
        float* pcm = nullptr;
        int sr = 0;
        int n = tiny_voca_synthesize(s->tiny_voca_ctx, text, &pcm, &sr);
        if (n <= 0 || !pcm)
            return nullptr;
        if (out_n_samples)
            *out_n_samples = n;
        return pcm;
    }
#endif
#ifdef CA_HAVE_SPEECHT5
    if (s->speecht5_ctx) {
        // SpeechT5 emits 16 kHz mono float; PCM is malloc'd, freed via crispasr_pcm_free.
        const std::string tts_lang = !s->target_language.empty() ? s->target_language : s->source_language;
        speecht5_tts_set_language(s->speecht5_ctx, tts_lang.c_str());
        return speecht5_tts_synthesize(s->speecht5_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_BARK
    if (s->bark_ctx) {
        return bark_synthesize(s->bark_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_OUTETTS
    if (s->outetts_ctx) {
        return outetts_synthesize(s->outetts_ctx, text, out_n_samples);
    }
#endif
#ifdef CA_HAVE_VOXCPM2
    if (s->voxcpm2_ctx) {
        // Return native 48 kHz PCM, matching output_sample_rate(), CLI and
        // bindings. The former 24 kHz decimation contradicted the getter and
        // made clients play/transcribe the result at double speed.
        return s->voxcpm2_ref_pcm.empty() ? voxcpm2_synthesize(s->voxcpm2_ctx, text, out_n_samples)
                                          : voxcpm2_synthesize_clone(s->voxcpm2_ctx, text, s->voxcpm2_ref_pcm.data(),
                                                                     (int)s->voxcpm2_ref_pcm.size(), out_n_samples);
    }
#endif
#ifdef CA_HAVE_INDEXTTS
    if (s->indextts_ctx) {
        // indextts outputs 24 kHz mono f32 (BigVGAN) — already the host's
        // playback rate, no resample needed. The cloning reference (24 kHz,
        // set via set_voice) is passed through; with none it refuses. Buffer is malloc'd / crispasr_pcm_free
        // compatible, same convention as kokoro / chatterbox.
        const float* ref = s->indextts_ref_pcm.empty() ? nullptr : s->indextts_ref_pcm.data();
        const int refN = (int)s->indextts_ref_pcm.size();
        float* pcm = indextts_synthesize(s->indextts_ctx, text, ref, refN, out_n_samples);
        if (!pcm)
            s->last_synth_error = "indextts synthesis failed; it needs a reference recording as its voice";
        return pcm;
    }
#endif
#ifdef CA_HAVE_F5TTS
    if (s->f5tts_ctx) {
        // F5-TTS outputs 24 kHz mono. Reference was already set via set_voice.
        float* pcm = nullptr;
        int sr = 0;
        int n = f5_tts_synthesize(s->f5tts_ctx, text, &pcm, &sr);
        if (n <= 0 || !pcm)
            return nullptr;
        *out_n_samples = n;
        return pcm;
    }
#endif
#ifdef CA_HAVE_IRODORI_TTS
    if (s->irodori_ctx) {
        // Irodori-TTS outputs 48 kHz mono. DAC-VAE decode pending (outputs silence placeholder).
        float* pcm = nullptr;
        int sr = 0;
        int n = irodori_tts_synthesize(s->irodori_ctx, text, &pcm, &sr);
        if (n <= 0 || !pcm)
            return nullptr;
        *out_n_samples = n;
        return pcm;
    }
#endif
#ifdef CA_HAVE_SUPERTONIC
    if (s->supertonic_ctx) {
        // Supertonic-3 outputs 44.1 kHz mono. Language follows the sticky
        // session languages (target first — this is the OUTPUT language).
        const std::string lang =
            !s->target_language.empty() ? s->target_language : (!s->source_language.empty() ? s->source_language : "");
        if (!lang.empty() && lang != "auto")
            supertonic_set_language(s->supertonic_ctx, lang.c_str());
        int n = 0;
        float* pcm = supertonic_synthesize(s->supertonic_ctx, text, &n);
        if (n <= 0 || !pcm)
            return nullptr;
        *out_n_samples = n;
        return pcm;
    }
#endif
#ifdef CA_HAVE_PARLER_TTS
    if (s->parler_tts_ctx) {
        // Parler outputs 44.1 kHz mono.
        // Temperature/seed set at open time or via set_temperature/set_tts_seed
        int n44 = 0;
        parler_tts_set_language(s->parler_tts_ctx,
                                (!s->target_language.empty() ? s->target_language : s->source_language).c_str());
        float* pcm44 = parler_tts_synthesize(s->parler_tts_ctx, text, &n44);
        if (!pcm44 || n44 <= 0) {
            if (pcm44)
                parler_tts_pcm_free(pcm44);
            return nullptr;
        }
        if (out_n_samples)
            *out_n_samples = n44;
        return pcm44;
    }
#endif
#ifdef CA_HAVE_PIPER
    if (s->piper_ctx) {
        // Piper synthesises at 22.05 kHz mono
        float* src = nullptr;
        int sr = 0;
        const int n = piper_tts_synthesize(s->piper_ctx, text, &src, &sr);
        if (!src || n <= 0) {
            if (src)
                free(src);
            return nullptr;
        }
        if (out_n_samples)
            *out_n_samples = n;
        return src;
    }
#endif
#ifdef CA_HAVE_MELOTTS
    if (s->melotts_ctx) {
        float* src = nullptr;
        int sr = 0;
        int n = melotts_synthesize(s->melotts_ctx, text, &src, &sr);
        if (!src || n <= 0) {
            if (src)
                free(src);
            return nullptr;
        }
#ifdef CA_HAVE_OPEN_VOICE2
        if (s->ov2_ctx && !s->ov2_ref_pcm.empty()) {
            int in_sr = crispasr_session_input_sample_rate(s);

            float* out_pcm = nullptr;
            const char* source_speaker = melotts_source_speaker(s->melotts_ctx);
            if (!openvoice2_set_source_speaker(s->ov2_ctx, source_speaker))
                openvoice2_set_source_speaker(s->ov2_ctx, nullptr);
            bool converted = openvoice2_convert(s->ov2_ctx, src, n, sr, s->ov2_ref_pcm.data(),
                                                (int)s->ov2_ref_pcm.size(), in_sr, &out_pcm, &n);

            free(src);

            if (!converted || !out_pcm || n <= 0) {
                free(out_pcm);
                // NOTE: In the cli, non-converted audio is returned. Here, we fail instead.
                fprintf(stderr, "crispasr[melo-tts]: voice conversion/cloning failed.\n");
                n = 0;
                return nullptr;
            }
            // Return the converter's native PCM; the rate getter reports it.
            src = out_pcm;
        }
#endif
        if (src && out_n_samples)
            *out_n_samples = n;
        return src;
    }
#endif
    return nullptr;
}

// Explicit attestation that the integrator accepts AI-content marking/disclosure
// responsibility. REQUIRED before crispasr_session_synthesize_raw() will return
// UNMARKED PCM; the default synthesize/streaming/S2S paths always watermark and
// are unaffected. `attestation` is a human-readable affirmation recorded for
// audit (an empty/NULL string still enables the opt-out but is logged as such).
// Mirrors the CLI --accept-marking-responsibility gate. Returns 0, or -1 on bad
// session.
CA_EXPORT int crispasr_session_accept_marking_responsibility(crispasr_session* s, const char* attestation) {
    if (!s)
        return -1;
    s->marking_responsibility_accepted = true;
    s->marking_attestation = attestation ? attestation : "(unspecified)";
    std::time_t t = std::time(nullptr);
    char ts[64];
    std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S%z", std::localtime(&t));
    fprintf(stderr, "[MARKING] ts=%s scope=abi attestation=\"%s\"\n", ts, s->marking_attestation.c_str());
    return 0;
}

// Warn once per session when synthesizing with a cloning voice and no marking
// attestation. The output IS watermarked (Art. 50(2) is discharged on every ABI
// path), but Art. 50(4) additionally requires a visible or audible disclosure
// for deepfakes, and the ABI cannot prepend one for the caller. The CLI and the
// server both do prepend it, so the same operation has a different disclosure
// posture depending on which surface you call — this line is what stops that
// asymmetry from being silent. Not a refusal, and not repeated per call.
static void crispasr_session_warn_unmarked_clone(crispasr_session* s) {
    if (!s || s->marking_responsibility_accepted || s->warned_clone_unmarked)
        return;
    // Art. 50(4) is owed for a clone OR for a preset voice that belongs to an
    // identifiable person — the audience cannot tell the two apart, and
    // Art. 3(60) does not ask them to. See crispasr_speaker_identity.h.
    const crispasr_voice::SpeakerIdentity identity = crispasr_voice::resolve_speaker_identity(
        s->speaker_identity_override, s->voice_pack_identity, crispasr_voice::SpeakerIdentity::Unknown);
    if (!crispasr_voice::requires_spoken_disclosure(s->voice_is_clone, identity))
        return;
    s->warned_clone_unmarked = true;
    std::time_t t = std::time(nullptr);
    char ts[64];
    std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S%z", std::localtime(&t));
    fprintf(stderr,
            "[MARKING] ts=%s scope=abi voice_clone=%s speaker_identity=%s watermark=yes spoken_disclaimer=no\n"
            "  crispasr: warning: this output is watermarked, but the ABI does not prepend the\n"
            "  spoken AI-disclosure that the CLI and server add. If you publish this audio you owe an\n"
            "  audible or visible \"AI-generated\" label yourself. Use\n"
            "  crispasr_session_get_disclaimer_pcm() (before set_voice) or\n"
            "  crispasr_session_disclaimer_text(); call\n"
            "  crispasr_session_accept_marking_responsibility() to silence this.\n",
            ts, s->voice_is_clone ? "yes" : "no", crispasr_voice::to_string(identity));
}

static void crispasr_session_apply_tts_padding(crispasr_session* s, float** pcm_ptr, int* out_n_samples) {
    if (!s || s->tts_pad_silence_ms <= 0 || !pcm_ptr || !*pcm_ptr || !out_n_samples || *out_n_samples <= 0)
        return;
    int sr = crispasr_session_output_sample_rate(s);
    if (sr <= 0)
        return;
    size_t pad_samples = (size_t)((double)s->tts_pad_silence_ms / 1000.0 * sr);
    if (pad_samples == 0)
        return;
    size_t orig_samples = *out_n_samples;
    size_t new_samples = orig_samples + pad_samples;
    float* new_pcm = (float*)malloc(new_samples * sizeof(float));
    if (new_pcm) {
        memset(new_pcm, 0, pad_samples * sizeof(float));
        memcpy(new_pcm + pad_samples, *pcm_ptr, orig_samples * sizeof(float));
        free(*pcm_ptr);
        *pcm_ptr = new_pcm;
        *out_n_samples = (int)new_samples;
    }
}

// Synthesize WITHOUT the watermark — an explicit provenance opt-out for callers
// that must DSP (speed change, mixing, concatenation) before embedding the mark
// themselves via crispasr_watermark_embed(). Because it yields unmarked PCM it is
// HARD-REFUSED (returns nullptr) unless the integrator first attests via
// crispasr_session_accept_marking_responsibility(). Most callers should use
// crispasr_session_synthesize() instead, which auto-watermarks by default.
CA_EXPORT float* crispasr_session_synthesize_raw(crispasr_session* s, const char* text, int* out_n_samples) {
    if (!s) {
        if (out_n_samples)
            *out_n_samples = 0;
        return nullptr;
    }
    if (!s->marking_responsibility_accepted) {
        s->last_synth_error = "crispasr_session_synthesize_raw returns UNMARKED audio and requires a prior "
                              "crispasr_session_accept_marking_responsibility() attestation (you accept the "
                              "AI-content marking/disclosure duty). Use crispasr_session_synthesize() for "
                              "watermarked output.";
        if (out_n_samples)
            *out_n_samples = 0;
        return nullptr;
    }
    float* pcm = crispasr_session_synthesize_raw_impl(s, text, out_n_samples);
    crispasr_session_apply_tts_padding(s, &pcm, out_n_samples);
    return pcm;
}

// Synthesize + auto-watermark. The default API — all TTS output is watermarked
// for EU AI Act Art. 50 provenance compliance, on EVERY C-ABI consumer (wasm /
// Python / Dart / Go / server), not just the CLI. Uses the robust, band-limited
// watermark (alpha<=0 → the #260 default, ~0.05) so the mark is reliably
// DETECTABLE yet inaudible — the faint 0.005 it used before was too weak to
// detect on real speech. Use synthesize_raw() to post-process PCM before marking.
CA_EXPORT float* crispasr_session_synthesize(crispasr_session* s, const char* text, int* out_n_samples) {
    crispasr_session_warn_unmarked_clone(s);
    float* pcm = crispasr_session_synthesize_raw_impl(s, text, out_n_samples);
    crispasr_session_apply_tts_padding(s, &pcm, out_n_samples);
    if (pcm && out_n_samples && *out_n_samples > 0) {
        crispasr_watermark_embed(pcm, *out_n_samples, -1.0f);
    }
    return pcm;
}

// Declare whose voice the current PRESET voice is: "real_person", "synthetic"
// or "unknown"/NULL. Outranks whatever the voice pack declares.
//
// This exists because `is a clone` and `is a real person` are different
// questions, and the ABI could only answer the first. A preset voice shipped
// inside a model can be an identifiable individual — a named donor, a corpus
// speaker — and synthesizing with it produces a deep fake under Art. 3(60)
// whether or not a recording ever passed through one of our bakers.
//
// Setting real_person makes the Art. 50(4) reminder below fire for a non-cloned
// voice. It does NOT require a consent attestation: whether that donor agreed
// to the model being trained is a licensing question settled upstream, which
// you cannot attest to and this ABI will not pretend you can.
//
// Returns 0, -1 on a bad session, -2 on an unrecognised value (which is left
// unchanged rather than silently becoming "unknown").
CA_EXPORT int crispasr_session_set_speaker_identity(crispasr_session* s, const char* identity) {
    if (!s)
        return -1;
    bool recognised = true;
    const crispasr_voice::SpeakerIdentity parsed =
        crispasr_voice::parse_speaker_identity(identity ? identity : "", &recognised);
    if (!recognised)
        return -2;
    s->speaker_identity_override = parsed;
    // A changed answer can turn the reminder on; let it fire again.
    s->warned_clone_unmarked = false;
    return 0;
}

// The canonical AI-disclosure text in English, identical to the one the CLI and
// server prepend to English output (core/ai_disclosure.h; other languages get a
// translation). Exposed so an
// integrator can render it as a VISIBLE label instead of, or as well as, an
// audible one — Art. 50(5) requires disclosures to meet accessibility
// requirements, and an audio-only disclosure is not accessible to a deaf user.
// Returns a static string; never NULL, never needs freeing.
CA_EXPORT const char* crispasr_session_disclaimer_text(void) {
    return core_ai_disclosure::text_en();
}

// Synthesize the spoken AI-disclosure in this session's NEUTRAL voice, for the
// caller to prepend to cloned output (Art. 50(4)).
//
// REFUSES (returns NULL) if a clone voice is already set. That restriction is
// the whole point of the function rather than a limitation of it: the CLI
// produces a neutral disclaimer by clearing tts_voice per call, and several
// backends need adapter-specific handling to honour that (see the voice-clearing
// comments in crispasr_backend_{dots_tts,irodori_tts,voxcpm2_tts}.cpp). On the
// ABI the voice has already been applied to the backend context by set_voice,
// and there is no uniform way to un-apply it. Synthesizing here anyway would
// risk speaking the disclosure IN THE CLONED VOICE — which makes the fake more
// convincing rather than less, and is worse than no disclaimer at all.
//
// So the supported order is: open session -> get_disclaimer_pcm() -> set_voice()
// -> synthesize() -> prepend. Caller owns the buffer; free with
// crispasr_pcm_free(). Sample rate is the backend-native one, same as
// crispasr_session_synthesize().
CA_EXPORT float* crispasr_session_get_disclaimer_pcm(crispasr_session* s, int* out_n_samples) {
    if (out_n_samples)
        *out_n_samples = 0;
    if (!s)
        return nullptr;
    if (s->voice_is_clone) {
        s->last_synth_error = "crispasr_session_get_disclaimer_pcm must be called BEFORE crispasr_session_set_voice() "
                              "installs a cloning voice: once the clone is applied there is no portable way to "
                              "synthesize in the neutral voice, and a disclaimer spoken in the cloned voice would "
                              "make the output more deceptive, not less. Open the session, fetch the disclaimer, "
                              "then set the voice.";
        return nullptr;
    }
    // In the language of the output, as in the CLI: a model set up for German
    // cannot be understood when it reads English text.
    const std::string text =
        core_ai_disclosure::text(!s->target_language.empty() ? s->target_language : s->source_language);
    if (text != s->disclaimer_text)
        s->disclaimer_pcm.clear();
    // Synthesize once per session, then hand out copies. The caller owns and
    // frees each buffer, so the cache holds the samples rather than the pointer.
    if (s->disclaimer_pcm.empty()) {
        int n = 0;
        float* fresh = crispasr_session_synthesize_raw_impl(s, text.c_str(), &n);
        if ((!fresh || n <= 0) && text != core_ai_disclosure::text_en()) {
            // a model that cannot speak the translation may still speak English
            free(fresh);
            fresh = crispasr_session_synthesize_raw_impl(s, core_ai_disclosure::text_en(), &n);
        }
        if (!fresh || n <= 0) {
            free(fresh);
            return nullptr;
        }
        s->disclaimer_text = text;
        s->disclaimer_pcm.assign(fresh, fresh + n);
        free(fresh);
    }
    const size_t n = s->disclaimer_pcm.size();
    float* out = (float*)malloc(n * sizeof(float));
    if (!out)
        return nullptr;
    std::memcpy(out, s->disclaimer_pcm.data(), n * sizeof(float));
    if (out_n_samples)
        *out_n_samples = (int)n;
    return out;
}

CA_EXPORT void crispasr_pcm_free(float* pcm) {
    free(pcm);
}

// Streaming synthesis: split `text` into sentence chunks and fire `cb` with the
// watermarked PCM of each chunk as it is produced — progressive delivery for
// embedders, without buffering the whole clip. Sample rate is the same as
// crispasr_session_synthesize (backend-native; caller-known). The PCM passed to
// `cb` is owned by this call (freed after `cb` returns); copy it if needed.
// `is_final` is 1 on the last chunk. Returns 0 on success, -1 on bad args.
CA_EXPORT int crispasr_session_synthesize_streaming(crispasr_session* s, const char* text, crispasr_pcm_stream_cb cb,
                                                    void* user_data) {
    if (!s || !text || !cb)
        return -1;

#ifdef CA_HAVE_POKKA
    // Pokka streams as upstream's stream(): its own chunk plan, "auto" language and voice settled once for the
    // whole text, audio blocks as the frames are generated (first after ~0.25 s of audio, then every 0.32 s).
    // Session post-processing as on the generic path below: padding on the first block, watermark on every block.
    if (s->pokka_tts_ctx) {
        crispasr_session_warn_unmarked_clone(s);
        struct Relay {
            crispasr_session* s;
            crispasr_pcm_stream_cb cb;
            void* user_data;
            int index, pad_ms;
        } relay{s, cb, user_data, 0, s->tts_pad_silence_ms};
        const std::string tts_lang = !s->target_language.empty() ? s->target_language : s->source_language;
        const int rc = pokka_tts_synthesize_stream(
            s->pokka_tts_ctx, text, tts_lang.empty() ? "en" : tts_lang.c_str(), nullptr,
            [](const float* pcm, int n, int is_final, void* u) -> int {
                Relay* r = (Relay*)u;
                int nn = n;
                float* buf = (float*)malloc((size_t)std::max(1, n) * sizeof(float));
                if (!buf)
                    return 1;
                if (n > 0)
                    memcpy(buf, pcm, (size_t)n * sizeof(float));
                r->s->tts_pad_silence_ms = r->index == 0 ? r->pad_ms : 0;
                crispasr_session_apply_tts_padding(r->s, &buf, &nn);
                if (nn > 0)
                    crispasr_watermark_embed(buf, nn, -1.0f);
                r->cb(nn > 0 ? buf : nullptr, nn, is_final, r->user_data);
                free(buf);
                r->index++;
                return 0;
            },
            &relay);
        s->tts_pad_silence_ms = relay.pad_ms;
        return rc < 0 ? -1 : 0;
    }
#endif

    // Sentence split on ASCII (. ! ? newline) and CJK (。！？) terminators; the
    // terminator stays with its sentence; whitespace-only pieces are dropped.
    const std::string t = text;
    std::vector<std::string> chunks;
    std::string cur;
    auto flush = [&]() {
        size_t a = cur.find_first_not_of(" \t\r\n");
        size_t b = cur.find_last_not_of(" \t\r\n");
        if (a != std::string::npos)
            chunks.push_back(cur.substr(a, b - a + 1));
        cur.clear();
    };
    for (size_t i = 0; i < t.size();) {
        unsigned char c = (unsigned char)t[i];
        size_t adv = 1;
        bool term = (c == '.' || c == '!' || c == '?' || c == '\n');
        if (!term && i + 2 < t.size()) {
            unsigned char b1 = (unsigned char)t[i + 1], b2 = (unsigned char)t[i + 2];
            if ((c == 0xE3 && b1 == 0x80 && b2 == 0x82) ||                 // 。
                (c == 0xEF && b1 == 0xBC && (b2 == 0x81 || b2 == 0x9F))) { // ！ ？
                term = true;
                adv = 3;
            }
        }
        cur.append(t, i, adv);
        i += adv;
        if (term)
            flush();
    }
    flush();
    if (chunks.empty())
        return 0;

    int original_pad_ms = s->tts_pad_silence_ms;
    for (size_t i = 0; i < chunks.size(); i++) {
        int n = 0;
        if (i > 0)
            s->tts_pad_silence_ms = 0;
        float* pcm = crispasr_session_synthesize(s, chunks[i].c_str(), &n);
        const int is_final = (i + 1 == chunks.size()) ? 1 : 0;
        cb(pcm && n > 0 ? pcm : nullptr, pcm ? n : 0, is_final, user_data);
        free(pcm);
    }
    s->tts_pad_silence_ms = original_pad_ms;
    return 0;
}

// =========================================================================
// Speech-to-Speech — audio in → audio out via a single model pass.
// =========================================================================

static float* crispasr_session_speech_to_speech_impl(crispasr_session* s, const float* in_samples, int n_in_samples,
                                                     char** out_text, int* out_n_samples) {
    if (!s || !in_samples || n_in_samples <= 0)
        return nullptr;
    if (out_n_samples)
        *out_n_samples = 0;
    if (out_text)
        *out_text = nullptr;

#ifdef CA_HAVE_LFM2_AUDIO
    if (s->lfm2_audio_ctx) {
        char* text = nullptr;
        int n = 0;
        lfm2_audio_set_seed(s->lfm2_audio_ctx, s->seed);
        float* pcm =
            lfm2_audio_speech_to_speech(s->lfm2_audio_ctx, in_samples, n_in_samples,
                                        s->source_language.empty() ? nullptr : s->source_language.c_str(), &text, &n);
        if (out_n_samples)
            *out_n_samples = n;
        if (out_text)
            *out_text = text;
        else
            free(text);
        return pcm;
    }
#endif
#ifdef CA_HAVE_MINI_OMNI2
    if (s->mini_omni2_ctx) {
        char* text = nullptr;
        int n = 0;
        float* pcm = mini_omni2_speech_to_speech(s->mini_omni2_ctx, in_samples, n_in_samples, &text, &n);
        if (out_n_samples)
            *out_n_samples = n;
        if (out_text)
            *out_text = text;
        else
            free(text);
        return pcm;
    }
#endif
#ifdef CA_HAVE_VOXCPM2_VAE
    if (s->voxcpm2_vae_ctx) {
        const float* vae_input = in_samples;
        int vae_input_count = n_in_samples;
        std::vector<float> resampled;
        if (s->pcm_sample_rate != 16000) {
            resampled = core_audio::resample_polyphase(in_samples, n_in_samples, s->pcm_sample_rate, 16000);
            vae_input = resampled.data();
            vae_input_count = (int)resampled.size();
        }

        int n = 0;
        float* pcm = voxcpm2_vae_upscale(s->voxcpm2_vae_ctx, vae_input, vae_input_count, &n);
        if (!pcm || n <= 0) {
            s->last_synth_error = "VoxCPM2 AudioVAE upscaler produced no audio";
            voxcpm2_vae_pcm_free(pcm);
            return nullptr;
        }
        if (out_n_samples)
            *out_n_samples = n;
        return pcm;
    }
#endif
#ifdef CA_HAVE_SIDON
    if (s->sidon_ctx) {
        const float* sidon_input = in_samples;
        int sidon_input_count = n_in_samples;
        std::vector<float> resampled;
        if (s->pcm_sample_rate != 16000) {
            resampled = core_audio::resample_polyphase(in_samples, n_in_samples, s->pcm_sample_rate, 16000);
            sidon_input = resampled.data();
            sidon_input_count = (int)resampled.size();
        }

        std::vector<float> restored = sidon_restore(s->sidon_ctx, sidon_input, sidon_input_count);
        if (restored.empty()) {
            s->last_synth_error = "Sidon restoration produced no audio";
            return nullptr;
        }
        float* pcm = (float*)malloc(restored.size() * sizeof(float));
        if (!pcm) {
            s->last_synth_error = "failed to allocate Sidon output";
            return nullptr;
        }
        memcpy(pcm, restored.data(), restored.size() * sizeof(float));
        if (out_n_samples)
            *out_n_samples = (int)restored.size();
        return pcm;
    }
#endif
#ifdef CA_HAVE_MEANVC2
    if (s->meanvc2_ctx) {
        int n = 0;
        float* pcm = meanvc2_convert(s->meanvc2_ctx, in_samples, n_in_samples, &n);
        if (!pcm || n <= 0) {
            s->last_synth_error = "MeanVC2 voice conversion produced no audio";
            if (pcm)
                meanvc2_free_audio(pcm);
            return nullptr;
        }
        if (out_n_samples)
            *out_n_samples = n;
        return pcm;
    }
#endif

    s->last_synth_error = "backend '" + s->backend + "' does not support speech-to-speech";
    return nullptr;
}

// Speech-to-speech with default-on AI-content watermark (EU AI Act Art. 50),
// consistent with the CLI/server and crispasr_session_synthesize. There is no
// unmarked S2S opt-out on the ABI; callers needing to post-process before marking
// should synthesize/convert via the raw+attested path instead.
CA_EXPORT float* crispasr_session_speech_to_speech(crispasr_session* s, const float* in_samples, int n_in_samples,
                                                   char** out_text, int* out_n_samples) {
    crispasr_session_warn_unmarked_clone(s);
    float* pcm = crispasr_session_speech_to_speech_impl(s, in_samples, n_in_samples, out_text, out_n_samples);
    if (pcm && out_n_samples && *out_n_samples > 0)
        crispasr_watermark_embed(pcm, *out_n_samples, -1.0f);
    return pcm;
}

// =========================================================================
// Hotwords / contextual biasing — session-level setter.
// =========================================================================

CA_EXPORT int crispasr_session_set_hotwords(crispasr_session* s, const char* hotwords, float boost) {
    if (!s)
        return -1;
    s->hotwords = hotwords ? hotwords : "";
    s->hotwords_boost = boost > 0.0f ? boost : 1.5f;

    // For parakeet CTC/TDT, apply immediately to the trie.
#ifdef CA_HAVE_PARAKEET
    if (s->parakeet_ctx) {
        if (s->hotwords.empty()) {
            parakeet_set_hotwords(s->parakeet_ctx, nullptr, 0, 0.0f);
        } else {
            // Parse comma-separated hotwords into an array of C strings.
            std::vector<std::string> hw_strings;
            std::istringstream iss(s->hotwords);
            std::string token;
            while (std::getline(iss, token, ',')) {
                // Trim whitespace.
                size_t start = token.find_first_not_of(" \t");
                size_t end = token.find_last_not_of(" \t");
                if (start != std::string::npos)
                    hw_strings.push_back(token.substr(start, end - start + 1));
            }
            std::vector<const char*> ptrs;
            ptrs.reserve(hw_strings.size());
            for (auto& w : hw_strings)
                ptrs.push_back(w.c_str());
            parakeet_set_hotwords(s->parakeet_ctx, ptrs.data(), (int)ptrs.size(), s->hotwords_boost);
        }
    }
#endif
#ifdef CA_HAVE_COHERE_V2
    // Cohere Transcribe 2: the same trie, biasing greedy decoding (an empty list clears it).
    if (s->cohere_v2_ctx) {
        std::vector<std::string> hw_strings;
        std::istringstream iss(s->hotwords);
        std::string token;
        while (std::getline(iss, token, ',')) {
            size_t start = token.find_first_not_of(" \t");
            size_t end = token.find_last_not_of(" \t");
            if (start != std::string::npos)
                hw_strings.push_back(token.substr(start, end - start + 1));
        }
        std::vector<const char*> ptrs;
        for (auto& w : hw_strings)
            ptrs.push_back(w.c_str());
        cohere_v2_set_hotwords(s->cohere_v2_ctx, ptrs.data(), (int)ptrs.size(), s->hotwords_boost);
    }
#endif

    // For LLM backends, hotwords are injected into the ask prompt at
    // transcribe time. The stored string is consumed in the transcribe
    // dispatch path via s->hotwords. No immediate action needed.
    return 0;
}

// Returns a human-readable error description when the last synthesize call
// returned nullptr. Empty string when the last call succeeded or no error
// detail is available. The returned pointer is owned by the session — valid
// until the next synthesize call or session close.
CA_EXPORT const char* crispasr_session_last_synth_error(crispasr_session* s) {
    if (!s)
        return "";
    return s->last_synth_error.c_str();
}

// =========================================================================
// Translation API — M2M-100 text-to-text translation
// =========================================================================

CA_EXPORT char* crispasr_session_translate_text(crispasr_session* s, const char* text, const char* src_lang,
                                                const char* tgt_lang, int max_tokens) {
    if (!s || !text || !src_lang || !tgt_lang)
        return nullptr;
#ifdef CA_HAVE_GEMMA4_E2B
    if (s->gemma4_e2b_ctx)
        return gemma4_e2b_translate_text((gemma4_e2b_context*)s->gemma4_e2b_ctx, text, src_lang, tgt_lang);
#endif
#ifdef CA_HAVE_M2M100
    if (s->m2m100_ctx) {
        if (s->beam_size_explicit)
            m2m100_set_beam_size(s->m2m100_ctx, s->beam_size);
        // Marian: 0 = the checkpoint's own max_length (m2m100's 200 otherwise).
        const int m2m_default_max = m2m100_is_marian(s->m2m100_ctx) ? 0 : 200;
        return m2m100_translate(s->m2m100_ctx, text, src_lang, tgt_lang, max_tokens > 0 ? max_tokens : m2m_default_max);
    }
#endif
#ifdef CA_HAVE_T5_TRANSLATE
    if (s->t5_translate_ctx) {
        if (s->beam_size_explicit)
            t5_translate_set_beam_size(s->t5_translate_ctx, s->beam_size);
        // MADLAD-400 picks the target language from a "<2xx> " tag
        // prepended to the source (t5_translate expects the caller to do
        // this; src_lang is unused — the encoder is language-agnostic).
        // Guard with t5_has_token so a plain flan-t5/mT5 GGUF, whose vocab
        // lacks the tag, isn't fed a garbage [▁,<unk>] prefix.
        std::string in = text;
        if (tgt_lang && tgt_lang[0]) {
            std::string tag = std::string("<2") + tgt_lang + ">";
            if (t5_has_token(s->t5_translate_ctx, tag.c_str()))
                in = tag + " " + in;
        }
        (void)src_lang;
        return t5_translate(s->t5_translate_ctx, in.c_str(), max_tokens > 0 ? max_tokens : 200);
    }
#endif
    (void)max_tokens;
    return nullptr;
}

// Free a string returned by `crispasr_session_translate_text`.  Mirrors
// the punc-side `crispasr_punc_free_text` symmetric-ownership pattern —
// without this, safe-Rust callers would need to drag in libc::free just
// to release a single malloc'd buffer.  No-op when `text` is nullptr.
CA_EXPORT void crispasr_session_translate_text_free(char* text) {
    free(text);
}

// =========================================================================
// Streaming session API (PLAN #62b — generalize stream_open from
// whisper_context* to crispasr_session*).
//
// Today only the whisper backend is wired through (it's what the
// rolling-window engine in `crispasr_stream_*` was built for); future
// backends (moonshine-streaming, kyutai-stt, voxtral4b) plug in here
// by routing `crispasr_session_stream_feed` to their native streaming
// entry points.
//
// Returns nullptr if the session's backend doesn't support streaming.
// =========================================================================

// 0: unavailable, 1: rolling windows, 2: persistent model caches,
// 3: text-prefix streaming (re-encodes accumulated audio).
// Stream kind 4 (utterance stream) needs a backend that transcribes speech. ASR is
// implied by the absence of the non-recognition verbs in the capability table.
static bool session_is_offline_asr(const crispasr_session* s) {
    if (!s || s->backend.empty())
        return false;
    const std::string runtime = core_backend::canonical_runtime_name(s->backend);
    for (int i = 0; i < core_backend_caps::k_backend_caps_count; ++i) {
        const auto& e = core_backend_caps::k_backend_caps[i];
        if (runtime != e.name)
            continue;
        const std::string caps = std::string(",") + e.caps_csv + ",";
        for (const char* verb : {",tts,", ",separate,", ",piano,", ",tab,", ",pitch,", ",chords,", ",beats,"})
            if (caps.find(verb) != std::string::npos)
                return false;
        return true;
    }
    return false;
}

// One transcription for the utterance stream: the same path as
// crispasr_session_transcribe_lang, minus the segment callbacks (partials would
// fire them several times per utterance). Words are seconds relative to `pcm`.
static bool session_transcribe_for_stream(crispasr_session* s, const std::string& lang, const float* pcm, int n,
                                          core_utt_stream::Result& out) {
    const char* l = lang.empty() ? nullptr : lang.c_str();
    if (!session_language_satisfiable(s, l))
        return false;
    crispasr_session_result* r = transcribe_autochunk(s, pcm, n, l);
    if (!r)
        return false;
    apply_session_hygiene(r, !s->hygiene_defer_merge);
    apply_session_punc_model(s, r);
    normalize_session_result_utf8(r);
    out.text.clear();
    out.words.clear();
    for (const auto& seg : r->segments) {
        out.text = core_utt_stream::join(out.text, seg.text);
        for (const auto& w : seg.words)
            out.words.push_back({core_utt_stream::trim(w.text), w.t0 / 100.0, w.t1 / 100.0});
    }
    crispasr_session_result_free(r);
    return true;
}

CA_EXPORT int crispasr_session_stream_kind(crispasr_session* s) {
    if (!s)
        return 0;
    if (s->tinyasr_model)
        return 2;
#ifdef CA_HAVE_NEMOTRON
    if (s->nemotron_ctx)
        return 2;
#endif
#ifdef CA_HAVE_QWEN3
    if (s->qwen3_ctx && !qwen3_asr_is_raon_speech(s->qwen3_ctx))
        return 3;
#endif
#ifdef CA_HAVE_VOXTRAL4B
    if (s->voxtral4b_ctx)
        return 2;
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_ctx && vibevoice_is_asr_streaming(s->vibevoice_ctx))
        return 2;
#endif
    if (s->whisper_ctx)
        return 1;
#if __has_include("kyutai_stt.h")
    if (s->kyutai_ctx)
        return 1;
#endif
#if __has_include("moonshine_streaming.h")
#ifdef CRISPASR_HAS_ONNX
    if (s->moonshine_onnx_ctx && moonshine_onnx_incremental(s->moonshine_onnx_ctx))
        return 2;
#endif
    if (s->moonshine_streaming_ctx)
        return 1;
#endif
#ifdef CA_HAVE_HIKARI
    if (s->hikari_ctx)
        return 2; // persistent simultaneous-policy session
#endif
#ifdef CA_HAVE_PARAKEET
    if (s->parakeet_ctx)
        return 1; // rolling window over parakeet_transcribe_ex
#endif
    // 4: utterance stream (energy VAD + re-decode) over an offline backend.
    return session_is_offline_asr(s) ? 4 : 0;
}

static int crispasr_stream_publish(crispasr_stream* w, const std::string& text) {
    if (text == w->out_text || text.empty())
        return 0;
    w->out_text = text;
    w->out_t1_s = w->stream_time_s;
    w->has_output = true;
    ++w->decode_counter;
    return 1;
}

CA_EXPORT crispasr_stream* crispasr_session_stream_open(crispasr_session* s, int n_threads, int step_ms, int length_ms,
                                                        int keep_ms, const char* language, int translate) {
    if (!s)
        return nullptr;
    // Speech translation is not supported by these recognition streams.
    if (translate && crispasr_session_stream_kind(s) >= 2)
        return nullptr;
    const std::string lang = language && *language ? language : s->source_language;
    if (s->tinyasr_model) {
        const std::string context = s->ask.empty() ? s->hotwords : s->ask + " " + s->hotwords;
        auto native = std::make_shared<crispasr_tinyasr::Live>(s->tinyasr_model, lang, s->beam_size, context);
        std::string error;
        if (!native->reset(error)) {
            fprintf(stderr, "crispasr[tinyasr]: %s\n", error.c_str());
            return nullptr;
        }
        auto stream = std::make_unique<crispasr_stream>();
        stream->append = [w = stream.get(), native](const float* pcm, int n, bool flush) {
            std::string error;
            int changed = 0;
            const auto update = [&](const std::string& text, bool) { changed |= crispasr_stream_publish(w, text); };
            if (!native->append(pcm, n, flush, update, error)) {
                fprintf(stderr, "crispasr[tinyasr]: %s\n", error.c_str());
                return -2;
            }
            return changed;
        };
        return stream.release();
    }
#ifdef CA_HAVE_NEMOTRON
    if (s->nemotron_ctx) {
        nemotron_set_language(s->nemotron_ctx, lang.empty() ? "auto" : lang.c_str());
        auto* ns = nemotron_stream_create(s->nemotron_ctx);
        if (!ns)
            return nullptr;
        auto* w = new crispasr_stream();
        auto raw = std::make_shared<std::string>();
        w->release = [ns]() { nemotron_stream_free(ns); };
        w->append = [w, ns, raw, s](const float* pcm, int n, bool flush) {
            struct Tokens {
                nemotron_context* ctx;
                std::string* text;
            } tokens{s->nemotron_ctx, raw.get()};
            auto cb = [](int id, float, void* data) {
                auto* t = static_cast<Tokens*>(data);
                const char* token = nemotron_token_to_str(t->ctx, id);
                if (!token)
                    return;
                std::string piece(token);
                size_t pos = 0;
                while ((pos = piece.find("\xe2\x96\x81", pos)) != std::string::npos) {
                    piece.replace(pos, 3, " ");
                    ++pos;
                }
                *t->text += piece;
            };
            if (!nemotron_stream_append(ns, pcm, n, flush, cb, &tokens))
                return -2;
            // Work on the cumulative raw text: a control tag can span tokens.
            std::string text = core_nemotron_text::strip_lang_tags(*raw);
            const auto pending = text.rfind('<');
            if (pending != std::string::npos && text.find('>', pending) == std::string::npos)
                text.erase(pending);
            const auto begin = text.find_first_not_of(' ');
            text = begin == std::string::npos ? "" : text.substr(begin);
            while (!text.empty() && text.back() == ' ')
                text.pop_back();
            return crispasr_stream_publish(w, text);
        };
        return w;
    }
#endif
#ifdef CA_HAVE_QWEN3
    if (s->qwen3_ctx && !qwen3_asr_is_raon_speech(s->qwen3_ctx)) {
        struct State {
            core_qwen3_stream::State algorithm;
            core_qwen3_stream::Hooks hooks;
            core_qwen3_stream::Schedule schedule;
            std::vector<float> pending;
            bool r2t2 = false;
            int chunk = 32000;
            int max_new = 256;
        };
        auto state = std::make_shared<State>();
        if (auto* meta = core_gguf::open_metadata(s->model_path.c_str())) {
            state->r2t2 = core_gguf::kv_str(meta, "qwen3asr.streaming_recipe", "") == "r2t2";
            gguf_free(meta);
        }
        // Stock defaults match QwenLM/Qwen3-ASR init_streaming_state.
        state->algorithm.cfg.stock_qwen = !state->r2t2;
        state->algorithm.cfg.unfixed_chunk_num = state->r2t2 ? 0 : 2;
        state->algorithm.cfg.unfixed_token_num = state->r2t2 ? 1 : 5;
        if (!lang.empty() && lang != "auto") {
            core_qwen3_stream::utf8_decode(ca_iso_to_english_lang(lang), state->algorithm.cfg.force_language);
        }
        state->schedule.init(2560, 2560);
        auto* ctx = s->qwen3_ctx;
        state->hooks.encode = [ctx](const std::string& text) {
            int n = 0;
            auto* ids = qwen3_asr_tokenize(ctx, text.c_str(), &n);
            if (!ids)
                throw std::runtime_error("Qwen streaming tokenization failed");
            std::vector<int32_t> result(ids, ids + n);
            free(ids);
            return result;
        };
        state->hooks.decode_bytes = [ctx](const std::vector<int32_t>& ids) {
            std::string text;
            for (int id : ids)
                text += gpt2_byte_decode(qwen3_asr_token_text(ctx, id));
            return text;
        };
        const std::string suffix =
            state->algorithm.cfg.force_language.empty()
                ? ""
                : "language " + core_qwen3_stream::utf8_encode(state->algorithm.cfg.force_language) + "<asr_text>";
        state->hooks.generate = [ctx, suffix](const std::vector<float>& audio, const std::string& prefix, int max_new) {
            bool ok = false;
            auto result = core_qwen3_stream_model::generate(ctx, false, audio, suffix + prefix, max_new, &ok);
            if (!ok)
                throw std::runtime_error("Qwen streaming inference failed");
            return result;
        };
        auto* w = new crispasr_stream();
        w->append = [w, state](const float* pcm, int n, bool flush) {
            try {
                if (n)
                    state->pending.insert(state->pending.end(), pcm, pcm + n);
                int changed = 0;
                auto chunk = [&]() { return state->r2t2 ? state->schedule.next_chunk_samples() : state->chunk; };
                while ((int)state->pending.size() >= chunk()) {
                    const int count = chunk();
                    const auto result =
                        core_qwen3_stream::step(state->algorithm, state->hooks, state->pending.data(), count,
                                                state->r2t2 ? state->schedule.max_new : state->max_new);
                    state->pending.erase(state->pending.begin(), state->pending.begin() + count);
                    if (state->r2t2)
                        state->schedule.update(result.fixed_text);
                    changed |= crispasr_stream_publish(w, core_qwen3_stream::utf8_encode(state->algorithm.text));
                }
                if (flush) {
                    core_qwen3_stream::finish(state->algorithm, state->hooks, state->pending.data(),
                                              state->pending.size(),
                                              state->r2t2 ? state->schedule.first_max_new : state->max_new);
                    state->pending.clear();
                    changed |= crispasr_stream_publish(w, core_qwen3_stream::utf8_encode(state->algorithm.text));
                }
                return changed;
            } catch (...) {
                return -2;
            }
        };
        return w;
    }
#endif
    if (s->whisper_ctx) {
        crispasr_stream* st =
            crispasr_stream_open(s->whisper_ctx, n_threads, step_ms, length_ms, keep_ms, language, translate);
        if (st) {
            st->audio_ctx = s->audio_ctx;
        }
        return st;
    }
#if __has_include("kyutai_stt.h")
    if (s->kyutai_ctx) {
        // Chunked-batch over a rolling window — see PLAN #62c.
        // n_threads/keep_ms/language/translate are unused here: kyutai
        // doesn't have language/translate flags, threads are configured at
        // model init, and the rolling window already carries left context.
        (void)n_threads;
        (void)keep_ms;
        (void)language;
        (void)translate;
        kyutai_stt_stream* ks = kyutai_stt_stream_open((kyutai_stt_context*)s->kyutai_ctx, step_ms, length_ms);
        if (!ks)
            return nullptr;
        auto* w = new crispasr_stream();
        w->kyutai_stream_state = ks;
        return w;
    }
#endif
#if __has_include("moonshine_streaming.h")
#ifdef CRISPASR_HAS_ONNX
    if (s->moonshine_onnx_ctx && moonshine_onnx_incremental(s->moonshine_onnx_ctx)) {
        moonshine_onnx_set_max_new_tokens(s->moonshine_onnx_ctx, s->max_new_tokens);
        auto* stream = moonshine_onnx_stream_open(s->moonshine_onnx_ctx, step_ms);
        if (!stream)
            return nullptr;
        auto* w = new crispasr_stream();
        w->moonshine_onnx_state = stream;
        return w;
    }
#endif
    if (s->moonshine_streaming_ctx) {
        // Same chunked-batch pattern as kyutai (PLAN #62c follow-on).
        // Despite the backend name, moonshine_streaming_transcribe is single-shot
        // — the "streaming" refers to the model architecture, not the API.
        (void)n_threads;
        (void)keep_ms;
        (void)language;
        (void)translate;
        moonshine_streaming_stream* ms = moonshine_streaming_stream_open(
            (moonshine_streaming_context*)s->moonshine_streaming_ctx, step_ms, length_ms);
        if (!ms)
            return nullptr;
        auto* w = new crispasr_stream();
        w->moonshine_streaming_state = ms;
        return w;
    }
#endif
#ifdef CA_HAVE_VOXTRAL4B
    if (s->voxtral4b_ctx) {
        // PLAN #7 — native incremental encoder + decode-on-flush.
        // step_ms / length_ms are accepted for ABI parity but currently
        // ignored (decode happens at flush in phase 1).
        (void)n_threads;
        (void)keep_ms;
        (void)language;
        (void)translate;
        voxtral4b_stream* vs = voxtral4b_stream_open(s->voxtral4b_ctx, step_ms, length_ms);
        if (!vs)
            return nullptr;
        auto* w = new crispasr_stream();
        w->voxtral4b_stream_state = vs;
        return w;
    }
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_ctx && vibevoice_is_asr_streaming(s->vibevoice_ctx)) {
        // The checkpoint fixes chunk/lookahead sizes. Preserve the common ABI
        // arguments for source compatibility, but do not reinterpret them.
        (void)n_threads;
        (void)step_ms;
        (void)length_ms;
        (void)keep_ms;
        (void)language;
        (void)translate;
        vibevoice_stream* vs = vibevoice_stream_open(s->vibevoice_ctx, nullptr);
        if (!vs)
            return nullptr;
        auto* w = new crispasr_stream();
        w->vibevoice_stream_state = vs;
        return w;
    }
#endif
#ifdef CA_HAVE_HIKARI
    if (s->hikari_ctx) {
        (void)n_threads;
        (void)keep_ms;
        (void)step_ms;
        (void)length_ms;
        const std::string tl = language ? language : s->target_language;
        const bool tr = translate || (!tl.empty() && tl != "en" && tl != "auto");
        hikari_set_task(s->hikari_ctx, tr ? 1 : 0, (!tl.empty() && tl != "auto") ? tl.c_str() : "en");
        if (s->hikari_refresh_stride >= 0) {
            hikari_set_refresh_stride(s->hikari_ctx, s->hikari_refresh_stride);
        }
        hikari_stream_reset(s->hikari_ctx);
        if (s->hikari_vad) {
            float z = 0.0f;
            whisper_vad_detect_speech(s->hikari_vad, &z, 0);
        }
        auto* w = new crispasr_stream();
        auto hc = s->hikari_ctx;
        w->append = [w, hc](const float* pcm, int n, bool flush) {
            int rc = 0;
            if (n > 0 && pcm) {
                rc = hikari_stream_push(hc, pcm, n);
            }
            if (flush) {
                rc = hikari_stream_flush(hc);
            }
            if (rc < 0)
                return -2;
            char* txt = hikari_stream_text(hc);
            std::string text_str = txt ? txt : "";
            if (txt)
                free(txt);
            return crispasr_stream_publish(w, text_str);
        };
        return w;
    }
#endif
#ifdef CA_HAVE_PARAKEET
    if (s->parakeet_ctx) {
        (void)n_threads;
        (void)language;
        (void)translate;
        auto* w = new crispasr_stream();
        auto pc = s->parakeet_ctx;
        auto state = std::make_shared<std::vector<float>>();
        const int step_samples = (step_ms > 0 ? step_ms : 1000) * 16;
        const int length_samples = (length_ms > 0 ? length_ms : 8000) * 16;
        auto pending = std::make_shared<std::vector<float>>();
        // The window can come back empty although somebody speaks (see parakeet_orchestrate.cpp). Decode it again at the
        // end of the stream and once when text gives way to nothing, not for every window of a long silence.
        const bool can_repair = !parakeet_vocab_is_japanese(pc) && !parakeet_uses_haas_longform(pc);
        auto had_text = std::make_shared<bool>(false);
        w->append = [w, pc, state, pending, step_samples, length_samples, can_repair, had_text](const float* pcm, int n,
                                                                                                bool flush) {
            if (n > 0 && pcm) {
                pending->insert(pending->end(), pcm, pcm + n);
            }
            if ((int)pending->size() < step_samples && !flush) {
                return 0;
            }
            state->insert(state->end(), pending->begin(), pending->end());
            pending->clear();
            if ((int)state->size() > length_samples) {
                const int drop = (int)state->size() - length_samples;
                state->erase(state->begin(), state->begin() + drop);
            }
            if (state->empty())
                return 0;
            parakeet_result* pr = parakeet_transcribe_ex(pc, state->data(), (int)state->size(), 0);
            if (!pr)
                return -2;
            std::string text = pr->text ? pr->text : "";
            parakeet_result_free(pr);
            if (text.empty() && can_repair && (flush || *had_text)) {
                parakeet_orchestrate_opts oo;
                oo.no_prints = true;
                for (const auto& seg :
                     parakeet_transcribe_segments(pc, state->data(), (int)state->size(), 0, false, oo))
                    text += (text.empty() ? "" : " ") + seg.text;
            }
            *had_text = !text.empty();
            return crispasr_stream_publish(w, text);
        };
        return w;
    }
#endif
    // Stream kind 4: any other ASR backend. step_ms paces the partial decodes
    // (default 1 s); utterances longer than max(length_ms, 20 s) are committed
    // at a word boundary; keep_ms (at least 0.5 s) is the pre-speech audio kept.
    if (!translate && session_is_offline_asr(s)) {
        auto* w = new crispasr_stream();
        w->n_threads = n_threads;
        core_utt_stream::Params p;
        if (step_ms > 0)
            p.partial_every_s = step_ms / 1000.0;
        if (length_ms > 20000)
            p.max_utt_s = length_ms / 1000.0;
        p.preroll_s = std::max(0.5, keep_ms / 1000.0);
        auto st = std::make_shared<core_utt_stream::Stream>(
            [s, lang](const float* pcm, int n, bool /*want_words*/, core_utt_stream::Result& out) {
                return session_transcribe_for_stream(s, lang, pcm, n, out);
            },
            p);
        w->append = [w, st](const float* pcm, int n, bool flush) {
            const int rc = st->feed(pcm, n, flush);
            if (rc < 0)
                return rc;
            // committed text is a prefix of text(); it can grow while text() stays the same (a flush
            // commits the partial), so update it before the change check.
            w->committed_bytes = (int64_t)st->committed().size();
            const std::string t = st->text();
            if (t.empty() || t == w->out_text)
                return 0;
            w->out_text = t;
            w->out_t0_s = 0.0;
            w->out_t1_s = st->time_s();
            w->has_output = true;
            ++w->decode_counter;
            return 1;
        };
        return w;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Source separation session API
// ---------------------------------------------------------------------------

CA_EXPORT int crispasr_session_separate(crispasr_session* s, const float* pcm_stereo, int n_samples) {
    if (!s || !pcm_stereo || n_samples <= 0)
        return -1;
#ifdef CA_HAVE_HTDEMUCS
    if (s->htdemucs_ctx) {
        if (s->htdemucs_last_result) {
            htdemucs_result_free(s->htdemucs_last_result);
            s->htdemucs_last_result = nullptr;
        }
        s->htdemucs_last_result = htdemucs_separate(s->htdemucs_ctx, pcm_stereo, n_samples);
        return s->htdemucs_last_result ? s->htdemucs_last_result->n_sources : -1;
    }
#endif
#ifdef CA_HAVE_MEL_BAND_ROFORMER
    if (s->mbr_ctx) {
        if (s->mbr_last_result) {
            mel_band_roformer_result_free(s->mbr_last_result);
            s->mbr_last_result = nullptr;
        }
        s->mbr_last_result = mel_band_roformer_separate(s->mbr_ctx, pcm_stereo, n_samples, /*in_channels=*/2);
        return s->mbr_last_result ? s->mbr_last_result->n_sources : -1;
    }
#endif
#ifdef CA_HAVE_SCNET
    if (s->scnet_ctx) {
        if (s->scnet_last_result) {
            scnet_result_free(s->scnet_last_result);
            s->scnet_last_result = nullptr;
        }
        s->scnet_last_result = scnet_separate(s->scnet_ctx, pcm_stereo, n_samples, /*in_channels=*/2);
        return s->scnet_last_result ? s->scnet_last_result->n_sources : -1;
    }
#endif
#ifdef CA_HAVE_MINI_BS_ROFORMER
    if (s->mini_bsr_ctx) {
        if (s->mini_bsr_last_result) {
            mini_bs_roformer_result_free(s->mini_bsr_last_result);
            s->mini_bsr_last_result = nullptr;
        }
        s->mini_bsr_last_result = mini_bs_roformer_separate(s->mini_bsr_ctx, pcm_stereo, n_samples, /*in_channels=*/2);
        return s->mini_bsr_last_result ? s->mini_bsr_last_result->n_sources : -1;
    }
#endif
#ifdef CA_HAVE_VOICE_ISOLATOR
    if (s->vi_ctx) {
        s->vi_stems.clear();
        s->vi_n_samples = 0;
        voice_isolator_result* r = voice_isolator_separate(s->vi_ctx, pcm_stereo, n_samples, /*in_channels=*/2);
        if (!r)
            return -1;
        s->vi_stems.assign((size_t)r->n_sources, std::vector<float>((size_t)r->n_samples * 2));
        for (int k = 0; k < r->n_sources; k++)
            for (int i = 0; i < r->n_samples; i++)
                s->vi_stems[k][2 * (size_t)i] = s->vi_stems[k][2 * (size_t)i + 1] = r->sources[k][i];
        s->vi_n_samples = r->n_samples;
        const int n = r->n_sources;
        voice_isolator_result_free(r);
        return n;
    }
#endif
#ifdef CA_HAVE_MT_SIDON
    if (s->mts_ctx) {
        // 0 stems is a valid outcome here: nobody speaks in the recording.
        s->mts_stems.clear();
        s->mts_n_samples = 0;
        mt_sidon_result* r = mt_sidon_separate(s->mts_ctx, pcm_stereo, n_samples, /*in_channels=*/2, /*n_speakers=*/0);
        if (!r)
            return -1;
        s->mts_stems.assign((size_t)r->n_sources, std::vector<float>((size_t)r->n_samples * 2));
        for (int k = 0; k < r->n_sources; k++)
            for (int i = 0; i < r->n_samples; i++)
                s->mts_stems[k][2 * (size_t)i] = s->mts_stems[k][2 * (size_t)i + 1] = r->sources[k][i];
        s->mts_n_samples = r->n_samples;
        const int n = r->n_sources;
        mt_sidon_result_free(r);
        return n;
    }
#endif
    return -1;
}

CA_EXPORT int crispasr_session_separate_n_stems(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_HTDEMUCS
    if (s->htdemucs_last_result)
        return s->htdemucs_last_result->n_sources;
#endif
#ifdef CA_HAVE_MEL_BAND_ROFORMER
    if (s->mbr_last_result)
        return s->mbr_last_result->n_sources;
#endif
#ifdef CA_HAVE_SCNET
    if (s->scnet_last_result)
        return s->scnet_last_result->n_sources;
#endif
#ifdef CA_HAVE_MINI_BS_ROFORMER
    if (s->mini_bsr_last_result)
        return s->mini_bsr_last_result->n_sources;
#endif
#ifdef CA_HAVE_VOICE_ISOLATOR
    if (!s->vi_stems.empty())
        return (int)s->vi_stems.size();
#endif
#ifdef CA_HAVE_MT_SIDON
    if (!s->mts_stems.empty())
        return (int)s->mts_stems.size();
#endif
    return 0;
}

CA_EXPORT const char* crispasr_session_separate_stem_name(crispasr_session* s, int stem_idx) {
    if (!s)
        return nullptr;
#ifdef CA_HAVE_HTDEMUCS
    if (s->htdemucs_last_result && stem_idx >= 0 && stem_idx < s->htdemucs_last_result->n_sources)
        return s->htdemucs_last_result->source_names[stem_idx];
#endif
#ifdef CA_HAVE_MEL_BAND_ROFORMER
    if (s->mbr_last_result && stem_idx >= 0 && stem_idx < s->mbr_last_result->n_sources)
        return s->mbr_last_result->source_names[stem_idx];
#endif
#ifdef CA_HAVE_SCNET
    if (s->scnet_last_result && stem_idx >= 0 && stem_idx < s->scnet_last_result->n_sources)
        return s->scnet_last_result->source_names[stem_idx];
#endif
#ifdef CA_HAVE_MINI_BS_ROFORMER
    if (s->mini_bsr_last_result && stem_idx >= 0 && stem_idx < s->mini_bsr_last_result->n_sources)
        return s->mini_bsr_last_result->source_names[stem_idx];
#endif
#ifdef CA_HAVE_VOICE_ISOLATOR
    if (s->vi_ctx && stem_idx >= 0 && stem_idx < (int)s->vi_stems.size())
        return voice_isolator_source_name(s->vi_ctx, stem_idx);
#endif
#ifdef CA_HAVE_MT_SIDON
    if (stem_idx >= 0 && stem_idx < (int)s->mts_stems.size())
        return mt_sidon_source_name(stem_idx);
#endif
    return nullptr;
}

CA_EXPORT const float* crispasr_session_separate_stem(crispasr_session* s, int stem_idx, int* out_n_samples) {
    if (!s)
        return nullptr;
#ifdef CA_HAVE_HTDEMUCS
    if (s->htdemucs_last_result && stem_idx >= 0 && stem_idx < s->htdemucs_last_result->n_sources) {
        if (out_n_samples)
            *out_n_samples = s->htdemucs_last_result->n_samples;
        return s->htdemucs_last_result->sources[stem_idx];
    }
#endif
#ifdef CA_HAVE_MEL_BAND_ROFORMER
    if (s->mbr_last_result && stem_idx >= 0 && stem_idx < s->mbr_last_result->n_sources) {
        if (out_n_samples)
            *out_n_samples = s->mbr_last_result->n_samples;
        return s->mbr_last_result->sources[stem_idx];
    }
#endif
#ifdef CA_HAVE_SCNET
    if (s->scnet_last_result && stem_idx >= 0 && stem_idx < s->scnet_last_result->n_sources) {
        if (out_n_samples)
            *out_n_samples = s->scnet_last_result->n_samples;
        return s->scnet_last_result->sources[stem_idx];
    }
#endif
#ifdef CA_HAVE_MINI_BS_ROFORMER
    if (s->mini_bsr_last_result && stem_idx >= 0 && stem_idx < s->mini_bsr_last_result->n_sources) {
        if (out_n_samples)
            *out_n_samples = s->mini_bsr_last_result->n_samples;
        return s->mini_bsr_last_result->sources[stem_idx];
    }
#endif
#ifdef CA_HAVE_VOICE_ISOLATOR
    if (stem_idx >= 0 && stem_idx < (int)s->vi_stems.size()) {
        if (out_n_samples)
            *out_n_samples = s->vi_n_samples;
        return s->vi_stems[stem_idx].data();
    }
#endif
#ifdef CA_HAVE_MT_SIDON
    if (stem_idx >= 0 && stem_idx < (int)s->mts_stems.size()) {
        if (out_n_samples)
            *out_n_samples = s->mts_n_samples;
        return s->mts_stems[stem_idx].data();
    }
#endif
    if (out_n_samples)
        *out_n_samples = 0;
    return nullptr;
}

CA_EXPORT int crispasr_session_separate_sample_rate(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_HTDEMUCS
    if (s->htdemucs_ctx)
        return htdemucs_sample_rate(s->htdemucs_ctx);
#endif
#ifdef CA_HAVE_MEL_BAND_ROFORMER
    if (s->mbr_ctx)
        return mel_band_roformer_sample_rate(s->mbr_ctx);
#endif
#ifdef CA_HAVE_SCNET
    if (s->scnet_ctx)
        return scnet_sample_rate(s->scnet_ctx);
#endif
#ifdef CA_HAVE_MINI_BS_ROFORMER
    if (s->mini_bsr_ctx)
        return mini_bs_roformer_sample_rate(s->mini_bsr_ctx);
#endif
#ifdef CA_HAVE_VOICE_ISOLATOR
    if (s->vi_ctx)
        return voice_isolator_sample_rate(s->vi_ctx);
#endif
#ifdef CA_HAVE_MT_SIDON
    if (s->mts_ctx)
        return mt_sidon_sample_rate(s->mts_ctx);
#endif
    return 0;
}

// ---------------------------------------------------------------------------
// Pitch (F0) session API
//
// Mirrors the separation block above: pitch frames are not crispasr_segments,
// so they get their own entry points rather than riding on transcribe().
// ---------------------------------------------------------------------------

CA_EXPORT int crispasr_session_pitch(crispasr_session* s, const float* pcm_16k, int n_samples, float hop_ms) {
    if (!s || !pcm_16k || n_samples <= 0)
        return -1;
#ifdef CA_HAVE_CREPE
    if (s->crepe_ctx) {
        const int n_max = crepe_n_frames(s->crepe_ctx, n_samples, hop_ms);
        if (n_max <= 0)
            return -1;
        s->crepe_last_frames.assign((size_t)n_max, crepe_frame{});
        const int n = crepe_compute_f0(s->crepe_ctx, pcm_16k, n_samples, hop_ms, s->crepe_last_frames.data(), n_max);
        if (n <= 0) {
            s->crepe_last_frames.clear();
            return -1;
        }
        s->crepe_last_frames.resize((size_t)n);
        return n;
    }
#endif
    (void)hop_ms;
    return -1;
}

CA_EXPORT int crispasr_session_pitch_n_frames(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_CREPE
    return (int)s->crepe_last_frames.size();
#else
    return 0;
#endif
}

CA_EXPORT int crispasr_session_pitch_frame(crispasr_session* s, int idx, float* out_time_ms, float* out_f0_hz,
                                           float* out_voiced_prob) {
    if (!s || idx < 0)
        return -1;
#ifdef CA_HAVE_CREPE
    if (idx < (int)s->crepe_last_frames.size()) {
        const crepe_frame& f = s->crepe_last_frames[(size_t)idx];
        if (out_time_ms)
            *out_time_ms = f.time_ms;
        if (out_f0_hz)
            *out_f0_hz = f.f0_hz;
        if (out_voiced_prob)
            *out_voiced_prob = f.voiced_prob;
        return 0;
    }
#else
    (void)out_time_ms;
    (void)out_f0_hz;
    (void)out_voiced_prob;
#endif
    return -1;
}

CA_EXPORT const float* crispasr_session_pitch_frames(crispasr_session* s, int* out_n_frames) {
    if (out_n_frames)
        *out_n_frames = 0;
    if (!s)
        return nullptr;
#ifdef CA_HAVE_CREPE
    if (!s->crepe_last_frames.empty()) {
        if (out_n_frames)
            *out_n_frames = (int)s->crepe_last_frames.size();
        // crepe_frame is three floats; the flat view is {time_ms, f0_hz,
        // voiced_prob} x n_frames, matching the Dart PitchFrame field order.
        return reinterpret_cast<const float*>(s->crepe_last_frames.data());
    }
#endif
    return nullptr;
}

CA_EXPORT int crispasr_session_pitch_sample_rate(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_CREPE
    if (s->crepe_ctx)
        return CREPE_SAMPLE_RATE;
#endif
    return 0;
}

// ---------------------------------------------------------------------------
// Voice conversion (SVC) session API
//
// This is the PRIMARY surface for RVC — deliberately not a CLI verb. The input
// is ContentVec features, which CrispASR does not produce (the consumer owns
// the content encoder), so a standalone command line could not run it.
//
// STOCHASTIC BY DESIGN: two RNG sites mean output varies run to run. Pass NULL
// for the noise buffers in production; pass explicit buffers to replay a draw,
// which is the only way to compare against another implementation.
// ---------------------------------------------------------------------------

CA_EXPORT int crispasr_session_convert(crispasr_session* s, const float* content, int n_frames, const float* f0_hz,
                                       int speaker_id, const float* noise_zp, const float* noise_sine) {
    if (!s || !content || !f0_hz || n_frames <= 0)
        return -1;
#ifdef CA_HAVE_RVC_SVC
    if (s->rvc_ctx) {
        if (s->rvc_last) {
            rvc_svc_result_free(s->rvc_last);
            s->rvc_last = nullptr;
        }
        s->rvc_last = rvc_svc_convert(s->rvc_ctx, content, n_frames, f0_hz, speaker_id, noise_zp, noise_sine);
        return s->rvc_last ? s->rvc_last->n_samples : -1;
    }
#endif
    (void)speaker_id;
    (void)noise_zp;
    (void)noise_sine;
    return -1;
}

CA_EXPORT const float* crispasr_session_convert_audio(crispasr_session* s, int* out_n_samples) {
    if (out_n_samples)
        *out_n_samples = 0;
    if (!s)
        return nullptr;
#ifdef CA_HAVE_RVC_SVC
    if (s->rvc_last) {
        if (out_n_samples)
            *out_n_samples = s->rvc_last->n_samples;
        return s->rvc_last->pcm;
    }
#endif
    return nullptr;
}

// The checkpoint's expected ContentVec dim (256 = v1/layer-9, 768 = v2/layer-12).
// Requested so a v1/v2 mismatch refuses LOUDLY rather than sounding subtly
// wrong — a consumer cannot make that check from its side.
CA_EXPORT int crispasr_session_convert_content_dim(crispasr_session* s) {
#ifdef CA_HAVE_RVC_SVC
    if (s && s->rvc_ctx)
        return rvc_svc_content_dim(s->rvc_ctx);
#else
    (void)s;
#endif
    return 0;
}

CA_EXPORT int crispasr_session_convert_n_speakers(crispasr_session* s) {
#ifdef CA_HAVE_RVC_SVC
    if (s && s->rvc_ctx)
        return rvc_svc_n_speakers(s->rvc_ctx);
#else
    (void)s;
#endif
    return 0;
}

// Output rate is a property of the checkpoint (32k/40k/48k), not a constant.
CA_EXPORT int crispasr_session_convert_sample_rate(crispasr_session* s) {
#ifdef CA_HAVE_RVC_SVC
    if (s && s->rvc_ctx)
        return rvc_svc_sample_rate(s->rvc_ctx);
#else
    (void)s;
#endif
    return 0;
}

CA_EXPORT int crispasr_session_convert_inter_channels(crispasr_session* s) {
#ifdef CA_HAVE_RVC_SVC
    if (s && s->rvc_ctx)
        return rvc_svc_inter_channels(s->rvc_ctx);
#else
    (void)s;
#endif
    return 0;
}

CA_EXPORT int crispasr_session_convert_upsample_product(crispasr_session* s) {
#ifdef CA_HAVE_RVC_SVC
    if (s && s->rvc_ctx)
        return rvc_svc_upsample_product(s->rvc_ctx);
#else
    (void)s;
#endif
    return 0;
}

// ---------------------------------------------------------------------------
// Chord recognition session API
//
// A chord timeline is not crispasr_segments either, so it follows pitch and
// piano: its own entry points, a flat float view for the bulk read, and a
// separate name lookup because the labels are strings.
// ---------------------------------------------------------------------------

// --- Guitar tablature (--tab) -------------------------------------------
//
// Task-shaped surface per docs/contributing.md §7: a run call returning a
// count, an n_* accessor, and a FLAT all-float view for the bulk read. Flat and
// all-float on purpose — a mixed int/float struct read through a float view
// misreads the int lanes in every binding.
//
// ⚠️ What crosses this boundary is EMISSION SCORES, not a decided tablature.
// The grid is [frame][string][class] log-probabilities; the constrained
// Viterbi/DP that picks a playable fingering (one note per string, fret range,
// capo, hand span) is the caller's. Do not argmax this and call it a tab.
CA_EXPORT int crispasr_session_tab(crispasr_session* s, const float* pcm, int n_samples, int sample_rate) {
    if (!s || !pcm || n_samples <= 0 || sample_rate <= 0)
        return -1;
#ifdef CA_HAVE_TABCNN
    if (s->tabcnn_ctx) {
        s->tabcnn_last_logp.clear();
        s->tabcnn_last_frames = 0;
        const int n = tabcnn_n_frames(s->tabcnn_ctx, n_samples, sample_rate);
        if (n <= 0)
            return -1;
        s->tabcnn_last_logp.resize((size_t)n * TABCNN_NUM_STRINGS * TABCNN_NUM_CLASSES);
        const int got = tabcnn_compute(s->tabcnn_ctx, pcm, n_samples, sample_rate, s->tabcnn_last_logp.data(), n);
        if (got <= 0) {
            s->tabcnn_last_logp.clear();
            return -1;
        }
        s->tabcnn_last_logp.resize((size_t)got * TABCNN_NUM_STRINGS * TABCNN_NUM_CLASSES);
        s->tabcnn_last_frames = got;
        return got;
    }
#endif
    (void)sample_rate;
    return -1;
}

CA_EXPORT int crispasr_session_tab_n_frames(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_TABCNN
    return s->tabcnn_last_frames;
#else
    return 0;
#endif
}

// Flat view: [frame][string][class] log-probabilities, frame-major. Valid until
// the next crispasr_session_tab call or session close.
CA_EXPORT const float* crispasr_session_tab_emissions(crispasr_session* s, int* out_n_frames, int* out_n_strings,
                                                      int* out_n_classes) {
    if (out_n_frames)
        *out_n_frames = 0;
    if (out_n_strings)
        *out_n_strings = 0;
    if (out_n_classes)
        *out_n_classes = 0;
    if (!s)
        return nullptr;
#ifdef CA_HAVE_TABCNN
    if (s->tabcnn_last_frames > 0 && !s->tabcnn_last_logp.empty()) {
        if (out_n_frames)
            *out_n_frames = s->tabcnn_last_frames;
        if (out_n_strings)
            *out_n_strings = TABCNN_NUM_STRINGS;
        if (out_n_classes)
            *out_n_classes = TABCNN_NUM_CLASSES;
        return s->tabcnn_last_logp.data();
    }
#endif
    return nullptr;
}

// The class index meaning "string not played". A decoder that guesses this
// wrong emits confidently wrong tablature with no error anywhere.
CA_EXPORT int crispasr_session_tab_silent_class(crispasr_session* s) {
    if (!s)
        return -1;
#ifdef CA_HAVE_TABCNN
    if (s->tabcnn_ctx)
        return tabcnn_silent_class(s->tabcnn_ctx);
#endif
    return -1;
}

// Seconds per frame, so a caller can place emissions on its own timeline.
CA_EXPORT float crispasr_session_tab_frame_period(crispasr_session* s) {
    if (!s)
        return 0.0f;
#ifdef CA_HAVE_TABCNN
    if (s->tabcnn_ctx)
        return tabcnn_frame_period(s->tabcnn_ctx);
#endif
    return 0.0f;
}

// Open-string MIDI pitch per string (0 = lowest), or -1. A capo/transpose-aware
// decoder needs these rather than hardcoding standard tuning.
CA_EXPORT int crispasr_session_tab_string_open_midi(crispasr_session* s, int string) {
    if (!s)
        return -1;
#ifdef CA_HAVE_TABCNN
    if (s->tabcnn_ctx)
        return tabcnn_string_open_midi(s->tabcnn_ctx, string);
#else
    (void)string;
#endif
    return -1;
}

CA_EXPORT int crispasr_session_chords(crispasr_session* s, const float* pcm, int n_samples, int sample_rate) {
    if (!s || !pcm || n_samples <= 0 || sample_rate <= 0)
        return -1;
#ifdef CA_HAVE_BTC_CHORDS
    if (s->btc_ctx) {
        s->btc_last_spans.clear();
        s->btc_last_names.clear();
        btc_chords_result* r = btc_chords_recognize(s->btc_ctx, pcm, n_samples, sample_rate);
        if (!r)
            return -1;
        s->btc_last_spans.reserve((size_t)r->n_spans * 4);
        s->btc_last_names.reserve((size_t)r->n_spans);
        for (int i = 0; i < r->n_spans; i++) {
            const btc_chord_span& sp = r->spans[i];
            s->btc_last_spans.push_back((float)sp.start_ms);
            s->btc_last_spans.push_back((float)sp.end_ms);
            s->btc_last_spans.push_back((float)sp.label);
            s->btc_last_spans.push_back(sp.confidence);
            const char* nm = btc_chords_label_name(s->btc_ctx, sp.label);
            s->btc_last_names.emplace_back(nm ? nm : "N");
        }
        const int n = r->n_spans;
        btc_chords_result_free(r);
        return n;
    }
#endif
    (void)sample_rate;
    return -1;
}

CA_EXPORT int crispasr_session_chords_n_spans(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_BTC_CHORDS
    return (int)s->btc_last_names.size();
#else
    return 0;
#endif
}

CA_EXPORT const float* crispasr_session_chords_spans(crispasr_session* s, int* out_n_spans) {
    if (out_n_spans)
        *out_n_spans = 0;
    if (!s)
        return nullptr;
#ifdef CA_HAVE_BTC_CHORDS
    if (!s->btc_last_names.empty()) {
        if (out_n_spans)
            *out_n_spans = (int)s->btc_last_names.size();
        return s->btc_last_spans.data();
    }
#endif
    return nullptr;
}

CA_EXPORT const char* crispasr_session_chords_span_name(crispasr_session* s, int idx) {
    if (!s || idx < 0)
        return nullptr;
#ifdef CA_HAVE_BTC_CHORDS
    if (idx < (int)s->btc_last_names.size())
        return s->btc_last_names[(size_t)idx].c_str();
#endif
    return nullptr;
}

CA_EXPORT int crispasr_session_chords_vocab_size(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_BTC_CHORDS
    if (s->btc_ctx)
        return btc_chords_vocab_size(s->btc_ctx);
#endif
    return 0;
}

// ---------------------------------------------------------------------------
// beats: audio in, a beat/downbeat grid out. Flat float view like chords, but
// with no name table — a beat has no label, only a time and a downbeat flag.
// ---------------------------------------------------------------------------

CA_EXPORT int crispasr_session_beats(crispasr_session* s, const float* pcm, int n_samples, int sample_rate) {
    if (!s || !pcm || n_samples <= 0 || sample_rate <= 0)
        return -1;
#ifdef CA_HAVE_BEAT_THIS
    if (s->beat_ctx) {
        if (sample_rate != beat_this_sample_rate(s->beat_ctx))
            return -1; // caller resamples; the CLI path uses read_audio_data for this
        s->beat_last_events.clear();
        // One event per frame is the peak-picker's hard ceiling, so this can
        // never truncate a real result.
        const int max_events = beat_this_n_frames(n_samples);
        std::vector<beat_this_event> ev((size_t)(max_events > 0 ? max_events : 1));
        const int n = beat_this_track(s->beat_ctx, pcm, n_samples, ev.data(), (int)ev.size());
        if (n < 0)
            return -1;
        s->beat_last_events.reserve((size_t)n * 2);
        for (int i = 0; i < n; i++) {
            s->beat_last_events.push_back(ev[(size_t)i].time_s);
            s->beat_last_events.push_back(ev[(size_t)i].is_downbeat ? 1.0f : 0.0f);
        }
        return n;
    }
#endif
    (void)sample_rate;
    return -1;
}

CA_EXPORT int crispasr_session_beats_n_events(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_BEAT_THIS
    return (int)(s->beat_last_events.size() / 2);
#else
    return 0;
#endif
}

CA_EXPORT const float* crispasr_session_beats_events(crispasr_session* s, int* out_n_events) {
    if (out_n_events)
        *out_n_events = 0;
    if (!s)
        return nullptr;
#ifdef CA_HAVE_BEAT_THIS
    if (!s->beat_last_events.empty()) {
        if (out_n_events)
            *out_n_events = (int)(s->beat_last_events.size() / 2);
        return s->beat_last_events.data();
    }
#endif
    return nullptr;
}

CA_EXPORT int crispasr_session_beats_sample_rate(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_BEAT_THIS
    if (s->beat_ctx)
        return beat_this_sample_rate(s->beat_ctx);
#endif
    return 0;
}

CA_EXPORT float crispasr_session_beats_tempo_bpm(crispasr_session* s) {
    if (!s)
        return 0.0f;
#ifdef CA_HAVE_BEAT_THIS
    const int n = (int)(s->beat_last_events.size() / 2);
    if (n < 2)
        return 0.0f;
    std::vector<beat_this_event> ev((size_t)n);
    for (int i = 0; i < n; i++) {
        ev[(size_t)i].time_s = s->beat_last_events[(size_t)i * 2];
        ev[(size_t)i].is_downbeat = s->beat_last_events[(size_t)i * 2 + 1] != 0.0f;
    }
    return beat_this_tempo_bpm(ev.data(), n);
#else
    return 0.0f;
#endif
}

CA_EXPORT int crispasr_session_piano(crispasr_session* s, const float* pcm_16k, int n_samples) {
    if (!s || !pcm_16k || n_samples <= 0)
        return -1;
#ifdef CA_HAVE_PIANO_TRANSCRIPTION
    if (s->piano_ctx) {
        s->piano_last_notes.clear();
        s->piano_last_programs.clear();
        piano_transcription_result res{};
        if (piano_transcription_transcribe(s->piano_ctx, pcm_16k, n_samples, &res) != 0)
            return -1;
        s->piano_last_notes.reserve((size_t)res.n_notes * 4);
        for (int i = 0; i < res.n_notes; i++) {
            const piano_note_event& e = res.note_events[i];
            // Runtime reports seconds; the C ABI is milliseconds throughout
            // (crispasr_session_pitch_frames is ms too) so convert once here
            // rather than leaving every binding to guess the unit.
            s->piano_last_notes.push_back(e.onset_time * 1000.0f);
            s->piano_last_notes.push_back(e.offset_time * 1000.0f);
            s->piano_last_notes.push_back((float)e.midi_note);
            s->piano_last_notes.push_back((float)e.velocity);
            // A piano model identifies no instrument; 0 would read as
            // "Acoustic Grand Piano" and be indistinguishable from a real
            // answer, so the absence is explicit.
            s->piano_last_programs.push_back(-1);
        }
        const int n = res.n_notes;
        piano_transcription_result_free(&res);
        return n;
    }
#endif
#ifdef CA_HAVE_BASIC_PITCH
    if (s->basic_pitch_ctx_) {
        // NOTE THE PARAMETER NAME: `pcm_16k` is a piano-transcription-ism.
        // Basic Pitch wants 22050 Hz — callers must ask
        // crispasr_session_piano_sample_rate() rather than assume 16 kHz.
        s->piano_last_notes.clear();
        s->piano_last_programs.clear();
        basic_pitch_result res{};
        if (basic_pitch_transcribe(s->basic_pitch_ctx_, pcm_16k, n_samples, &res) != 0)
            return -1;
        s->piano_last_notes.reserve((size_t)res.n_notes * 4);
        for (int i = 0; i < res.n_notes; i++) {
            const basic_pitch_note_event& e = res.notes[i];
            s->piano_last_notes.push_back(e.start_time * 1000.0f);
            s->piano_last_notes.push_back(e.end_time * 1000.0f);
            s->piano_last_notes.push_back((float)e.midi_note);
            s->piano_last_notes.push_back((float)e.velocity);
            s->piano_last_programs.push_back(-1); // instrument-agnostic
        }
        const int n = res.n_notes;
        basic_pitch_result_free(&res);
        return n;
    }
#endif
#ifdef CA_HAVE_MT3
    if (s->mt3_ctx) {
        // `pcm_16k` really is 16 kHz here. The flat layout stays
        // [start_ms, end_ms, midi, velocity] because widening it would break
        // every existing reader; the GM program goes into the parallel array
        // that crispasr_session_piano_note_programs hands out.
        s->piano_last_notes.clear();
        s->piano_last_programs.clear();
        mt3_result res{};
        if (mt3_transcribe(s->mt3_ctx, pcm_16k, n_samples, &res) != 0)
            return -1;
        s->piano_last_notes.reserve((size_t)res.n_notes * 4);
        for (int i = 0; i < res.n_notes; i++) {
            const mt3_note_event& e = res.notes[i];
            s->piano_last_notes.push_back(e.start_time * 1000.0f);
            s->piano_last_notes.push_back(e.end_time * 1000.0f);
            s->piano_last_notes.push_back((float)e.pitch);
            s->piano_last_notes.push_back((float)e.velocity);
            // Drums are channel 10 in GM and carry no meaningful program, so
            // they are reported as the dedicated sentinel rather than as
            // whatever program field the model happened to emit.
            s->piano_last_programs.push_back(e.is_drum ? 128 : e.program);
        }
        const int n = res.n_notes;
        mt3_result_free(&res);
        return n;
    }
#endif
#ifdef CA_HAVE_ONSETS_AND_FRAMES
    if (s->oaf_ctx) {
        // `pcm_16k` really is 16 kHz here.
        s->piano_last_notes.clear();
        s->piano_last_programs.clear();
        onsets_and_frames_result res{};
        if (onsets_and_frames_transcribe(s->oaf_ctx, pcm_16k, n_samples, &res) != 0)
            return -1;
        s->piano_last_notes.reserve((size_t)res.n_notes * 4);
        for (int i = 0; i < res.n_notes; i++) {
            const onsets_and_frames_note_event& e = res.note_events[i];
            s->piano_last_notes.push_back(e.onset_time * 1000.0f);
            s->piano_last_notes.push_back(e.offset_time * 1000.0f);
            s->piano_last_notes.push_back((float)e.midi_note);
            s->piano_last_notes.push_back((float)e.velocity);
            // A piano model identifies no instrument; -1, not 0 (= grand
            // piano), so a caller can tell "unknown" from "acoustic piano".
            s->piano_last_programs.push_back(-1);
        }
        const int n = res.n_notes;
        onsets_and_frames_result_free(&res);
        return n;
    }
#endif
#ifdef CA_HAVE_HFT_TRANSFORMER
    if (s->hft_ctx) {
        // `pcm_16k` really is 16 kHz here.
        s->piano_last_notes.clear();
        s->piano_last_programs.clear();
        hft_transformer_result res{};
        if (hft_transformer_transcribe(s->hft_ctx, pcm_16k, n_samples, &res) != 0)
            return -1;
        s->piano_last_notes.reserve((size_t)res.n_notes * 4);
        for (int i = 0; i < res.n_notes; i++) {
            const hft_transformer_note_event& e = res.note_events[i];
            s->piano_last_notes.push_back(e.onset_time * 1000.0f);
            s->piano_last_notes.push_back(e.offset_time * 1000.0f);
            s->piano_last_notes.push_back((float)e.midi_note);
            s->piano_last_notes.push_back((float)e.velocity);
            // A piano model identifies no instrument; -1, not 0 (= grand
            // piano), so a caller can tell "unknown" from "acoustic piano".
            s->piano_last_programs.push_back(-1);
        }
        const int n = res.n_notes;
        hft_transformer_result_free(&res);
        return n;
    }
#endif
    return -1;
}

CA_EXPORT int crispasr_session_piano_n_notes(crispasr_session* s) {
    if (!s)
        return 0;
#if defined(CA_HAVE_PIANO_TRANSCRIPTION) || defined(CA_HAVE_BASIC_PITCH) || defined(CA_HAVE_MT3) ||                    \
    defined(CA_HAVE_ONSETS_AND_FRAMES) || defined(CA_HAVE_HFT_TRANSFORMER)
    return (int)(s->piano_last_notes.size() / 4);
#else
    return 0;
#endif
}

CA_EXPORT const float* crispasr_session_piano_notes(crispasr_session* s, int* out_n_notes) {
    if (out_n_notes)
        *out_n_notes = 0;
    if (!s)
        return nullptr;
#if defined(CA_HAVE_PIANO_TRANSCRIPTION) || defined(CA_HAVE_BASIC_PITCH) || defined(CA_HAVE_MT3) ||                    \
    defined(CA_HAVE_ONSETS_AND_FRAMES) || defined(CA_HAVE_HFT_TRANSFORMER)
    // The guard matches crispasr_session_piano_n_notes. It used to be
    // CA_HAVE_PIANO_TRANSCRIPTION alone, so a build with basic-pitch or MT3
    // but without piano-transcription reported a note count and then handed
    // back nullptr.
    if (s->piano_last_notes.empty())
        return nullptr;
    if (out_n_notes)
        *out_n_notes = (int)(s->piano_last_notes.size() / 4);
    return s->piano_last_notes.data();
#else
    return nullptr;
#endif
}

CA_EXPORT const int* crispasr_session_piano_note_programs(crispasr_session* s, int* out_n_notes) {
    if (out_n_notes)
        *out_n_notes = 0;
    if (!s)
        return nullptr;
#if defined(CA_HAVE_PIANO_TRANSCRIPTION) || defined(CA_HAVE_BASIC_PITCH) || defined(CA_HAVE_MT3) ||                    \
    defined(CA_HAVE_ONSETS_AND_FRAMES) || defined(CA_HAVE_HFT_TRANSFORMER)
    if (s->piano_last_programs.empty())
        return nullptr;
    if (out_n_notes)
        *out_n_notes = (int)s->piano_last_programs.size();
    return s->piano_last_programs.data();
#else
    return nullptr;
#endif
}

CA_EXPORT int crispasr_session_piano_sample_rate(crispasr_session* s) {
    if (!s)
        return 0;
#ifdef CA_HAVE_PIANO_TRANSCRIPTION
    if (s->piano_ctx)
        return (int)piano_transcription_sample_rate(s->piano_ctx);
#endif
#ifdef CA_HAVE_BASIC_PITCH
    if (s->basic_pitch_ctx_)
        return (int)basic_pitch_sample_rate(s->basic_pitch_ctx_);
#endif
#ifdef CA_HAVE_MT3
    if (s->mt3_ctx)
        return (int)mt3_sample_rate(s->mt3_ctx);
#endif
#ifdef CA_HAVE_ONSETS_AND_FRAMES
    if (s->oaf_ctx)
        return (int)onsets_and_frames_sample_rate(s->oaf_ctx);
#endif
#ifdef CA_HAVE_HFT_TRANSFORMER
    if (s->hft_ctx)
        return (int)hft_transformer_sample_rate(s->hft_ctx);
#endif
    return 0;
}


CA_EXPORT void crispasr_session_close(crispasr_session* s) {
    if (!s)
        return;
    {
        // Unregister from the session-less polling API before teardown so a
        // concurrent drain can't touch a dying session (see g_stream_session).
        std::lock_guard<std::mutex> reg(g_stream_session_mtx);
        if (g_stream_session == s)
            g_stream_session = nullptr;
    }

    if (!s->last_voice_samples_tmp_wav.empty()) {
        std::error_code ec;
        std::filesystem::remove(s->last_voice_samples_tmp_wav, ec); // best effort
    }
#ifdef CA_HAVE_FIREREDPUNC
    if (s->punc_ctx)
        fireredpunc_free((fireredpunc_context*)s->punc_ctx);
#endif
#ifdef CA_HAVE_PCS
    if (s->pcs_ctx)
        pcs_free((pcs_context*)s->pcs_ctx);
#endif
    if (s->whisper_ctx)
        whisper_free(s->whisper_ctx);
#ifdef CA_HAVE_PARAKEET
    if (s->parakeet_ctx)
        parakeet_free(s->parakeet_ctx);
#endif
#ifdef CA_HAVE_NEMOTRON
    if (s->nemotron_ctx)
        nemotron_free(s->nemotron_ctx);
#endif
#ifdef CA_HAVE_GIGAAM
    if (s->gigaam_ctx)
        gigaam_free(s->gigaam_ctx);
#endif
#ifdef CA_HAVE_XASR
    if (s->xasr_ctx)
        xasr_free(s->xasr_ctx);
#endif
#ifdef CA_HAVE_DOLPHIN
    if (s->dolphin_ctx)
        dolphin_free(s->dolphin_ctx);
#endif
#ifdef CA_HAVE_CANARY
    if (s->canary_ctx)
        canary_free(s->canary_ctx);
#endif
#ifdef CA_HAVE_CANARY_QWEN
    if (s->canary_qwen_ctx)
        canary_qwen_free(s->canary_qwen_ctx);
#endif
#ifdef CA_HAVE_INDEX_ECHO
    if (s->index_echo_ctx)
        index_echo_free(s->index_echo_ctx);
#endif
#ifdef CA_HAVE_LFM2_AUDIO
    if (s->lfm2_audio_ctx)
        lfm2_audio_free(s->lfm2_audio_ctx);
#endif
#ifdef CA_HAVE_LFM3_AUDIO
    if (s->lfm3_audio_ctx)
        lfm3_audio_free(s->lfm3_audio_ctx);
#endif
#ifdef CA_HAVE_MINI_OMNI2
    if (s->mini_omni2_ctx)
        mini_omni2_free(s->mini_omni2_ctx);
#endif
#ifdef CA_HAVE_SIDON
    if (s->sidon_ctx)
        sidon_free(s->sidon_ctx);
#endif
#ifdef CA_HAVE_QWEN3
    if (s->qwen3_ctx)
        qwen3_asr_free(s->qwen3_ctx);
#endif
#ifdef CA_HAVE_HIGGS_STT
    if (s->higgs_ctx)
        higgs_stt_free(s->higgs_ctx);
#endif
#ifdef CA_HAVE_COHERE_V2
    if (s->cohere_v2_ctx)
        cohere_v2_free(s->cohere_v2_ctx);
#endif
#ifdef CA_HAVE_COHERE
    if (s->cohere_ctx)
        cohere_free(s->cohere_ctx);
#endif
#ifdef CA_HAVE_GRANITE
    if (s->granite_ctx)
        granite_speech_free(s->granite_ctx);
#endif
#ifdef CA_HAVE_GRANITE_NLE
    if (s->granite_nle_ctx)
        granite_nle_free(s->granite_nle_ctx);
#endif
#ifdef CA_HAVE_FUNASR
    if (s->funasr_ctx)
        funasr_free(s->funasr_ctx);
#endif
#ifdef CA_HAVE_PARAFORMER
    if (s->paraformer_ctx)
        paraformer_free(s->paraformer_ctx);
#endif
#ifdef CA_HAVE_SENSEVOICE
    if (s->sensevoice_ctx)
        sensevoice_free(s->sensevoice_ctx);
#endif
#ifdef CA_HAVE_CTC
    if (s->ctc_ctx)
        canary_ctc_free(s->ctc_ctx);
#endif
#ifdef CA_HAVE_VOXTRAL
    if (s->voxtral_ctx)
        voxtral_free(s->voxtral_ctx);
#endif
#ifdef CA_HAVE_VOXTRAL4B
    if (s->voxtral4b_ctx)
        voxtral4b_free(s->voxtral4b_ctx);
#endif
#ifdef CA_HAVE_WAV2VEC2
    if (s->wav2vec2_ctx) {
        delete s->wav2vec2_ctx;
    }
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_ctx)
        vibevoice_free(s->vibevoice_ctx);
#endif
#ifdef CA_HAVE_KUGELAUDIO
    if (s->kugelaudio_ctx)
        kugelaudio_free(s->kugelaudio_ctx);
#endif
#ifdef CA_HAVE_ZONOS
    if (s->zonos_ctx)
        zonos_tts_free(s->zonos_ctx);
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx)
        qwen3_tts_free(s->qwen3_tts_ctx);
#endif
#ifdef CA_HAVE_MIOTTS
    if (s->miotts_ctx)
        miotts_free(s->miotts_ctx);
#endif
#ifdef CA_HAVE_ZONOS3
    if (s->zonos3_ctx)
        zonos3_tts_free(s->zonos3_ctx);
#endif
#ifdef CA_HAVE_ARKTTS
    if (s->arktts_ctx)
        arktts_free(s->arktts_ctx);
#endif
#ifdef CA_HAVE_CONFUCIUS4_TTS
    if (s->confucius4_ctx)
        confucius4_tts_free(s->confucius4_ctx);
#endif
#ifdef CA_HAVE_BT2_TTS
    if (s->bt2_ctx)
        breeze_tts_2_free(s->bt2_ctx);
#endif
#ifdef CA_HAVE_PIANO_TRANSCRIPTION
    if (s->piano_ctx)
        piano_transcription_free(s->piano_ctx);
#endif
#ifdef CA_HAVE_BASIC_PITCH
    if (s->basic_pitch_ctx_)
        basic_pitch_free(s->basic_pitch_ctx_);
#endif
#ifdef CA_HAVE_MT3
    if (s->mt3_ctx)
        mt3_free(s->mt3_ctx);
#endif
#ifdef CA_HAVE_ONSETS_AND_FRAMES
    if (s->oaf_ctx)
        onsets_and_frames_free(s->oaf_ctx);
#endif
#ifdef CA_HAVE_HFT_TRANSFORMER
    if (s->hft_ctx)
        hft_transformer_free(s->hft_ctx);
#endif
#ifdef CA_HAVE_MOSS_TTS
    if (s->moss_tts_ctx)
        moss_tts_free(s->moss_tts_ctx);
#endif
#ifdef CA_HAVE_MOSS_TTS_LOCAL
    if (s->moss_tts_local_ctx)
        moss_tts_local_free(s->moss_tts_local_ctx);
    if (s->moss_tts_local_params) {
        std::free(const_cast<int32_t*>(s->moss_tts_local_params->ref_codes));
        std::free(s->moss_tts_local_params);
    }
#endif
#ifdef CA_HAVE_OMNIVOICE
    if (s->omnivoice_ctx)
        omnivoice_free(s->omnivoice_ctx);
#endif
#ifdef CA_HAVE_GLMASR
    if (s->glmasr_ctx)
        glm_asr_free((glm_asr_context*)s->glmasr_ctx);
#endif
#ifdef CA_HAVE_HTDEMUCS
    if (s->htdemucs_last_result)
        htdemucs_result_free(s->htdemucs_last_result);
    if (s->htdemucs_ctx)
        htdemucs_free(s->htdemucs_ctx);
#endif
#ifdef CA_HAVE_MEL_BAND_ROFORMER
    if (s->mbr_last_result)
        mel_band_roformer_result_free(s->mbr_last_result);
    if (s->mbr_ctx)
        mel_band_roformer_free(s->mbr_ctx);
#endif
#ifdef CA_HAVE_SCNET
    if (s->scnet_last_result)
        scnet_result_free(s->scnet_last_result);
    if (s->scnet_ctx)
        scnet_free(s->scnet_ctx);
#endif
#ifdef CA_HAVE_MINI_BS_ROFORMER
    if (s->mini_bsr_last_result)
        mini_bs_roformer_result_free(s->mini_bsr_last_result);
    if (s->mini_bsr_ctx)
        mini_bs_roformer_free(s->mini_bsr_ctx);
#endif
#ifdef CA_HAVE_VOICE_ISOLATOR
    if (s->vi_ctx)
        voice_isolator_free(s->vi_ctx);
#endif
#ifdef CA_HAVE_MT_SIDON
    if (s->mts_ctx)
        mt_sidon_free(s->mts_ctx);
#endif
#ifdef CA_HAVE_RVC_SVC
    if (s->rvc_last)
        rvc_svc_result_free(s->rvc_last);
    if (s->rvc_ctx)
        rvc_svc_free(s->rvc_ctx);
#endif
#ifdef CA_HAVE_MEANVC2
    if (s->meanvc2_ctx)
        meanvc2_free(s->meanvc2_ctx);
#endif
#ifdef CA_HAVE_BTC_CHORDS
    if (s->btc_ctx)
        btc_chords_free(s->btc_ctx);
#endif
#ifdef CA_HAVE_TABCNN
    if (s->tabcnn_ctx)
        tabcnn_free(s->tabcnn_ctx);
#endif
#ifdef CA_HAVE_BEAT_THIS
    if (s->beat_ctx)
        beat_this_free(s->beat_ctx);
#endif
#ifdef CA_HAVE_CREPE
    if (s->crepe_ctx)
        crepe_free(s->crepe_ctx);
#endif
#ifdef CA_HAVE_KYUTAI
    if (s->kyutai_ctx)
        kyutai_stt_free((kyutai_stt_context*)s->kyutai_ctx);
#endif
#ifdef CA_HAVE_FIRERED
    if (s->firered_ctx)
        firered_asr_free((firered_asr_context*)s->firered_ctx);
#endif
#ifdef CA_HAVE_HIKARI
    if (s->hikari_ctx)
        hikari_free(s->hikari_ctx);
    if (s->hikari_vad)
        whisper_vad_free(s->hikari_vad);
#endif
#ifdef CA_HAVE_MOONSHINE
    if (s->moonshine_ctx)
        moonshine_free((moonshine_context*)s->moonshine_ctx);
#endif
#ifdef CA_HAVE_MOONSHINE_STREAMING
#ifdef CRISPASR_HAS_ONNX
    if (s->moonshine_onnx_ctx)
        moonshine_onnx_close(s->moonshine_onnx_ctx);
#endif
    if (s->moonshine_streaming_ctx)
        moonshine_streaming_free((moonshine_streaming_context*)s->moonshine_streaming_ctx);
#endif
#ifdef CA_HAVE_GEMMA4_E2B
    if (s->gemma4_e2b_ctx)
        gemma4_e2b_free((gemma4_e2b_context*)s->gemma4_e2b_ctx);
#endif
#ifdef CA_HAVE_OMNIASR
    if (s->omniasr_ctx)
        omniasr_free((omniasr_context*)s->omniasr_ctx);
#endif
#ifdef CA_HAVE_ORPHEUS
    if (s->orpheus_ctx)
        orpheus_free(s->orpheus_ctx);
#endif
#ifdef CA_HAVE_KOKORO
    if (s->kokoro_ctx)
        kokoro_free(s->kokoro_ctx);
#endif
#ifdef CA_HAVE_VOXTRAL_TTS
    if (s->voxtral_tts_ctx)
        voxtral_tts_free(s->voxtral_tts_ctx);
#endif
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx)
        chatterbox_free(s->chatterbox_ctx);
#endif
#ifdef CA_HAVE_BANANAMIND_TTS
    if (s->bananamind_tts_ctx)
        bananamind_tts_free(s->bananamind_tts_ctx);
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx)
        tada_free(s->tada_ctx);
#endif
#ifdef CA_HAVE_OUTETTS
    if (s->outetts_ctx)
        outetts_free(s->outetts_ctx);
#endif
#ifdef CA_HAVE_CSM
    if (s->csm_tts_ctx)
        csm_tts_free(s->csm_tts_ctx);
#endif
#ifdef CA_HAVE_DIA
    if (s->dia_tts_ctx)
        dia_tts_free(s->dia_tts_ctx);
#endif
#ifdef CA_HAVE_FIREREDTTS3
    if (s->fireredtts3_ctx)
        fireredtts3_tts_free(s->fireredtts3_ctx);
#endif
#ifdef CA_HAVE_DOTS_TTS
    if (s->dots_tts_ctx)
        dots_tts_free(s->dots_tts_ctx);
#endif
#ifdef CA_HAVE_POCKET
    if (s->pocket_tts_ctx)
        pocket_tts_free(s->pocket_tts_ctx);
#endif
#ifdef CA_HAVE_POKKA
    if (s->pokka_tts_ctx)
        pokka_tts_free(s->pokka_tts_ctx);
#endif
#ifdef CA_HAVE_FASTPITCH
    if (s->fastpitch_ctx)
        fastpitch_tts_free(s->fastpitch_ctx);
#endif
#ifdef CRISPASR_HAVE_MMS_GRC
    mms_grc_free(s->mms_grc_ctx);
#endif
#ifdef CA_HAVE_TINY_VOCA
    if (s->tiny_voca_ctx)
        tiny_voca_free(s->tiny_voca_ctx);
#endif
#ifdef CA_HAVE_SPEECHT5
    if (s->speecht5_ctx)
        speecht5_tts_free(s->speecht5_ctx);
#endif
#ifdef CA_HAVE_BARK
    if (s->bark_ctx)
        bark_free(s->bark_ctx);
#endif
#ifdef CA_HAVE_PARLER_TTS
    if (s->parler_tts_ctx)
        parler_tts_free(s->parler_tts_ctx);
#endif
#ifdef CA_HAVE_VOXCPM2
    if (s->voxcpm2_ctx)
        voxcpm2_free(s->voxcpm2_ctx);
#endif
#ifdef CA_HAVE_VOXCPM2_VAE
    if (s->voxcpm2_vae_ctx)
        voxcpm2_vae_free(s->voxcpm2_vae_ctx);
#endif
#ifdef CA_HAVE_COSYVOICE3
    if (s->cosyvoice3_ctx)
        cosyvoice3_tts_free(s->cosyvoice3_ctx);
#endif
#ifdef CA_HAVE_INDEXTTS
    if (s->indextts_ctx)
        indextts_free(s->indextts_ctx);
#endif
#ifdef CA_HAVE_F5TTS
    if (s->f5tts_ctx)
        f5_tts_free(s->f5tts_ctx);
#endif
#ifdef CA_HAVE_IRODORI_TTS
    if (s->irodori_ctx)
        irodori_tts_free(s->irodori_ctx);
#endif
#ifdef CA_HAVE_SUPERTONIC
    if (s->supertonic_ctx)
        supertonic_free(s->supertonic_ctx);
#endif
#ifdef CA_HAVE_PIPER
    if (s->piper_ctx)
        piper_tts_free(s->piper_ctx);
#endif
#ifdef CA_HAVE_MELOTTS
    if (s->melotts_ctx)
        melotts_free(s->melotts_ctx);
#endif
#ifdef CA_HAVE_OPEN_VOICE2
    if (s->ov2_ctx)
        openvoice2_free(s->ov2_ctx);
#endif
#ifdef CA_HAVE_M2M100
    if (s->m2m100_ctx)
        m2m100_free(s->m2m100_ctx);
#endif
#ifdef CA_HAVE_T5_TRANSLATE
    if (s->t5_translate_ctx)
        t5_translate_free(s->t5_translate_ctx);
#endif
#ifdef CA_HAVE_MIMO_ASR
    if (s->mimo_asr_ctx)
        mimo_asr_free(s->mimo_asr_ctx);
#endif
#ifdef CA_HAVE_ARK_ASR
    if (s->ark_asr_ctx)
        ark_asr_free(s->ark_asr_ctx);
#endif
#ifdef CA_HAVE_MOSS_AUDIO
    if (s->moss_audio_ctx)
        moss_audio_free(s->moss_audio_ctx);
#endif
#ifdef CA_HAVE_HOJO_ASR
    if (s->hojo_asr_ctx)
        hojo_asr_free(s->hojo_asr_ctx);
#endif
#ifdef CA_HAVE_MOSS_TRANSCRIBE
    if (s->moss_transcribe_ctx)
        moss_transcribe_free(s->moss_transcribe_ctx);
#ifdef CA_HAVE_JAIS_ASR
    if (s->jais_asr_ctx)
        jais_asr_free(s->jais_asr_ctx);
#endif
#endif
#ifdef CA_HAVE_MOSS_DIARIZE
    if (s->moss_diarize_ctx)
        moss_diarize_free(s->moss_diarize_ctx);
#endif
#ifdef CA_HAVE_DOTS_SCRIBE
    if (s->dots_scribe_ctx)
        dots_scribe_free(s->dots_scribe_ctx);
#endif
    delete s;
}

// =========================================================================
// Standalone punctuation restoration
// =========================================================================
// Entry points outside the session API, so any consumer (the Rust PuncModel,
// Python, Go ...) can load a punc model once and call it on arbitrary text.
//
// `model` takes what `--punc-model` takes: an alias (auto | firered |
// fullstop | punctuate-all | pcs; auto-downloaded on first use) or a .gguf
// path. The loader is picked from the GGUF's general.architecture - "pcs"
// -> PCS (punctuation + capitalisation + segmentation), "fireredpunc" ->
// FireRedPunc / fullstop-punc / punctuate-all - so a path of either family
// works, and anything else fails here with nullptr instead of loading as
// FireRedPunc and crashing on the first process() call (#460).

namespace {
struct ca_punc_handle {
    int kind = 0; // 1 = fireredpunc family, 2 = pcs
    void* ctx = nullptr;
};
} // namespace

CA_EXPORT void* crispasr_punc_init(const char* model) {
    if (!model || !*model)
        return nullptr;
    const crispasr_punc_spec spec = crispasr_resolve_punc_model(model);
    if (spec.kind == crispasr_punc_kind::none)
        return nullptr;
    std::string path = spec.direct_path;
    if (path.empty() && !spec.cache_filename.empty())
        path = crispasr_cache::ensure_cached_file(spec.cache_filename, spec.url, /*quiet=*/true, "crispasr[punc]", "");
    if (path.empty())
        return nullptr;

    std::string arch;
    if (gguf_context* meta = core_gguf::open_metadata(path.c_str())) {
        arch = core_gguf::kv_str(meta, "general.architecture", "");
        core_gguf::free_metadata(meta);
    } else {
        fprintf(stderr, "crispasr_punc_init: cannot read '%s' as GGUF\n", path.c_str());
        return nullptr;
    }
    auto* h = new ca_punc_handle();
    if (arch == "pcs") {
#ifdef CA_HAVE_PCS
        h->kind = 2;
        h->ctx = (void*)pcs_init(path.c_str());
#endif
    } else if (arch == "fireredpunc") {
#ifdef CA_HAVE_FIREREDPUNC
        h->kind = 1;
        h->ctx = (void*)fireredpunc_init(path.c_str());
#endif
    } else {
        fprintf(stderr,
                "crispasr_punc_init: '%s' has architecture '%s' - not a punctuation model "
                "(expected fireredpunc or pcs)\n",
                path.c_str(), arch.c_str());
    }
    if (!h->ctx) {
        delete h;
        return nullptr;
    }
    return h;
}

CA_EXPORT const char* crispasr_punc_process(void* handle, const char* text) {
    auto* h = (ca_punc_handle*)handle;
    if (!h || !h->ctx || !text)
        return nullptr;
#ifdef CA_HAVE_PCS
    if (h->kind == 2)
        return pcs_process((pcs_context*)h->ctx, text);
#endif
#ifdef CA_HAVE_FIREREDPUNC
    if (h->kind == 1)
        return fireredpunc_process((fireredpunc_context*)h->ctx, text);
#endif
    return nullptr;
}

CA_EXPORT void crispasr_punc_free_text(const char* text) {
    free(const_cast<char*>(text));
}

CA_EXPORT void crispasr_punc_free(void* handle) {
    auto* h = (ca_punc_handle*)handle;
    if (!h)
        return;
#ifdef CA_HAVE_PCS
    if (h->kind == 2)
        pcs_free((pcs_context*)h->ctx);
#endif
#ifdef CA_HAVE_FIREREDPUNC
    if (h->kind == 1)
        fireredpunc_free((fireredpunc_context*)h->ctx);
#endif
    delete h;
}

// =========================================================================
// Truecaser — standalone text post-processing (init → process → free).
// Three backends: statistical (`truecaser`), BiLSTM (`truecaser_lstm`),
// and CRF (`truecaser_crf`). The `crispasr_truecase_init` dispatcher
// probes the GGUF architecture to pick the right backend automatically.
// All three share the same C-ABI surface. Process returns a malloc'd
// string; free it with `crispasr_truecase_free_text`.
// =========================================================================

#if defined(CA_HAVE_TRUECASER_LSTM)
CA_EXPORT void* crispasr_truecase_init(const char* model_path) {
    // Prefer LSTM when available (97.9% F1 on German).
    return (void*)truecaser_lstm_init(model_path);
}
CA_EXPORT const char* crispasr_truecase_process(void* ctx, const char* text) {
    return truecaser_lstm_process((truecaser_lstm_context*)ctx, text);
}
CA_EXPORT void crispasr_truecase_free_text(const char* text) {
    free(const_cast<char*>(text));
}
CA_EXPORT void crispasr_truecase_free(void* ctx) {
    truecaser_lstm_free((truecaser_lstm_context*)ctx);
}
#elif defined(CA_HAVE_TRUECASER)
CA_EXPORT void* crispasr_truecase_init(const char* model_path) {
    return (void*)truecaser_init(model_path);
}
CA_EXPORT const char* crispasr_truecase_process(void* ctx, const char* text) {
    return truecaser_process((truecaser_context*)ctx, text);
}
CA_EXPORT void crispasr_truecase_free_text(const char* text) {
    free(const_cast<char*>(text));
}
CA_EXPORT void crispasr_truecase_free(void* ctx) {
    truecaser_free((truecaser_context*)ctx);
}
#else
CA_EXPORT void* crispasr_truecase_init(const char*) {
    return nullptr;
}
CA_EXPORT const char* crispasr_truecase_process(void*, const char*) {
    return nullptr;
}
CA_EXPORT void crispasr_truecase_free_text(const char*) {}
CA_EXPORT void crispasr_truecase_free(void*) {}
#endif

// =========================================================================
// PCS — Punctuation + Capitalization + Sentence-boundary Detection.
// Single GGUF model, standalone post-processing.
// =========================================================================

#ifdef CA_HAVE_PCS
CA_EXPORT void* crispasr_pcs_init(const char* model_path) {
    return (void*)pcs_init(model_path);
}
CA_EXPORT const char* crispasr_pcs_process(void* ctx, const char* text) {
    return pcs_process((pcs_context*)ctx, text);
}
CA_EXPORT void crispasr_pcs_free_text(const char* text) {
    free(const_cast<char*>(text));
}
CA_EXPORT void crispasr_pcs_free(void* ctx) {
    pcs_free((pcs_context*)ctx);
}
#else
CA_EXPORT void* crispasr_pcs_init(const char*) {
    return nullptr;
}
CA_EXPORT const char* crispasr_pcs_process(void*, const char*) {
    return nullptr;
}
CA_EXPORT void crispasr_pcs_free_text(const char*) {}
CA_EXPORT void crispasr_pcs_free(void*) {}
#endif

// =========================================================================
// Parallel transcription wrapper
// =========================================================================
//
// Thin C-ABI wrapper around whisper_full_parallel for Dart FFI. Tracks
// progress via the module-level g_progress atomic (same as the session
// path's progress callback).

CA_EXPORT int crispasr_transcribe_parallel(struct whisper_context* ctx, struct whisper_full_params params,
                                           const float* samples, int n_samples, int n_processors) {
    g_progress.store(0, std::memory_order_relaxed);
    int rc = whisper_full_parallel(ctx, params, samples, n_samples, n_processors);
    g_progress.store(-1, std::memory_order_relaxed);
    return rc;
}

CA_EXPORT int crispasr_transcribe_parallel_by_ref(struct whisper_context* ctx, const struct whisper_full_params* params,
                                                  const float* samples, int n_samples, int n_processors) {
    if (!ctx || !params || !samples || n_samples <= 0 || n_processors <= 0)
        return -1;
    return crispasr_transcribe_parallel(ctx, *params, samples, n_samples, n_processors);
}

// =========================================================================
// Version reporting — identifies the C-ABI build to every consumer
// (CLI, Dart, Python, Rust). Bump when breaking or extending the surface.
// =========================================================================

CA_EXPORT const char* crispasr_c_api_version(void) {
    // 0.7.1 — Pointer-safe progress-tracking parallel Whisper transcription.
    // Existing struct-by-value callers remain supported.
    // 0.7.0 — Adds exact canonical default-bundle enumeration for the
    // model registry (primary, companion, extras, and licence gate).
    // Pure addition; no symbol renames or signature changes.
    // 0.6.0 — Adds CrisperWeaver parity: crispasr_get_progress /
    // crispasr_reset_progress (atomic progress polling for Dart FFI),
    // crispasr_audio_load_stereo (stereo PCM decode),
    // crispasr_transcribe_parallel (whisper_full_parallel wrapper),
    // crispasr_ctx_params_set_dtw / crispasr_token_dtw_t (DTW
    // timestamp init + getter). Pure addition; no symbol renames.
    // 0.5.3 — Adds `crispasr_truecase_*` (init/process/free/free_text)
    // and `crispasr_pcs_*` (init/process/free/free_text) standalone
    // text post-processors. Pure addition; no symbol renames.
    // 0.5.2 — Adds `crispasr_text_detect_language` (text-LID via the
    // internal `text_lid_dispatch` façade — CLD3 + GlotLID-V3 +
    // LID-176 routed by GGUF architecture).  Mirrors the audio-side
    // `crispasr_detect_language_pcm` return-code contract.
    // 0.5.1 — Adds `crispasr_session_translate_text_free`.
    // Pure addition; no symbol renames or signature changes.
    return "0.7.1";
}

// Backwards-compatibility alias. The Dart smoke test and any 0.4.x-era
// consumer probed `crispasr_dart_helpers_version`. The symbol was renamed
// when the file moved to `crispasr_c_api.cpp` (no longer Dart-specific).
// TODO: remove once all in-tree consumers are updated and a major-version
// bump is cut.
CA_EXPORT const char* crispasr_dart_helpers_version(void) {
    return crispasr_c_api_version();
}

// =========================================================================
// Kokoro per-language model + voice routing — re-exports of the
// crispasr_kokoro_* helpers from src/kokoro.cpp so they're visible to
// every wrapper. See src/kokoro.h for full semantics. (PLAN #56 opt 2b)
// =========================================================================

#ifdef CA_HAVE_KOKORO
CA_EXPORT bool crispasr_kokoro_lang_is_german_abi(const char* lang) {
    return crispasr_kokoro_lang_is_german(lang);
}

CA_EXPORT bool crispasr_kokoro_lang_has_native_voice_abi(const char* lang) {
    return crispasr_kokoro_lang_has_native_voice(lang);
}

CA_EXPORT int crispasr_kokoro_resolve_model_for_lang_abi(const char* model_path, const char* lang, char* out_path,
                                                         int out_path_len) {
    return crispasr_kokoro_resolve_model_for_lang(model_path, lang, out_path, out_path_len);
}

CA_EXPORT int crispasr_kokoro_resolve_fallback_voice_abi(const char* model_path, const char* lang, char* out_path,
                                                         int out_path_len, char* out_picked, int out_picked_len) {
    return crispasr_kokoro_resolve_fallback_voice(model_path, lang, out_path, out_path_len, out_picked, out_picked_len);
}

// Drop the per-session phoneme cache. No-op if the session has no kokoro
// context loaded. Returns 0 on success, -1 if `s` is null. (PLAN #56 #5)
CA_EXPORT int crispasr_session_kokoro_clear_phoneme_cache(crispasr_session* s) {
    if (!s)
        return -1;
    if (s->kokoro_ctx)
        kokoro_phoneme_cache_clear(s->kokoro_ctx);
    return 0;
}
#else
CA_EXPORT bool crispasr_kokoro_lang_is_german_abi(const char*) {
    return false;
}
CA_EXPORT bool crispasr_kokoro_lang_has_native_voice_abi(const char*) {
    return false;
}
CA_EXPORT int crispasr_kokoro_resolve_model_for_lang_abi(const char*, const char*, char*, int) {
    return 1;
}
CA_EXPORT int crispasr_kokoro_resolve_fallback_voice_abi(const char*, const char*, char*, int, char*, int) {
    return 2;
}
CA_EXPORT int crispasr_session_kokoro_clear_phoneme_cache(crispasr_session*) {
    return 0;
}
#endif

// =========================================================================
// Sticky session-state setters (PLAN #59 partial unblock).
//
// These close gaps between CLI flags and what wrappers can reach.
// Per-call args (e.g. transcribe_lang's `language`) still win when
// supplied; these are the fallback. Returns 0 on success, -1 on null
// session, -2 if backend doesn't accept the value at runtime.
// =========================================================================

// Sticky source-language hint. Used by canary, cohere, voxtral, voxtral4b,
// whisper. Empty string clears.
CA_EXPORT int crispasr_session_set_source_language(crispasr_session* s, const char* lang) {
    if (!s)
        return -1;
    s->source_language = (lang ? lang : "");
    return 0;
}

// Word timestamps on/off (default on). Backends that compute them with extra work (Cohere
// Transcribe 2: two encoder heads plus a forced alignment, ~100-180 ms per 25 s on an M1) skip
// that work when off; their segments then carry no words. Other backends ignore it.
CA_EXPORT int crispasr_session_set_word_timestamps(crispasr_session* s, int enabled) {
    if (!s)
        return -1;
    s->word_timestamps = enabled != 0;
    return 0;
}

// Sticky transcript mode for backends that write more than one kind of transcript.
// Cohere Transcribe 2: "verbatim" (default; keeps fillers and repetitions) or
// "clean". "" or NULL restores the default. Returns -2 for an unknown mode; other
// backends ignore the setting.
CA_EXPORT int crispasr_session_set_transcript_mode(crispasr_session* s, const char* mode) {
    if (!s)
        return -1;
    const std::string m = mode ? mode : "";
    if (!m.empty() && m != "verbatim" && m != "clean")
        return -2;
    s->transcript_mode = m;
    return 0;
}

// Sticky target-language. When set and ≠ source_language, canary/cohere
// emit a translation instead of an ASR transcript. Whisper uses
// translate=true with target=en. Empty string clears.
CA_EXPORT int crispasr_session_set_target_language(crispasr_session* s, const char* lang) {
    if (!s)
        return -1;
    s->target_language = (lang ? lang : "");
    return 0;
}

// #329 — the language a voice-cloning REFERENCE clip is spoken in (ISO-ish,
// "" clears). Only cross-lingual-capable TTS backends read it (cosyvoice3
// today): when it differs from the requested output language the reference
// transcript is dropped so the clone speaks the target language instead of
// carrying the reference's accent. Optional — the backend otherwise infers it
// from the voice-bank entry or the reference transcript, which cannot answer
// for a short transcript. This is the session mirror of the CLI's
// `--source-lang`; it exists as its own setter because for TTS
// crispasr_session_set_source_language already doubles as the output-language
// fallback.
CA_EXPORT int crispasr_session_set_tts_reference_language(crispasr_session* s, const char* lang) {
    if (!s)
        return -1;
    s->tts_reference_language = (lang ? lang : "");
    return 0;
}

// Sticky punctuation toggle. canary/cohere honour it natively (per-call
// arg); LLM-style backends rely on the post-process strip. Default true.
CA_EXPORT int crispasr_session_set_punctuation(crispasr_session* s, int enable) {
    if (!s)
        return -1;
    s->punctuation = (enable != 0);
    return 0;
}

// Select + load a punctuation-restoration model on the session, the same way
// the CLI `--punc-model` and the server do. `punc_model` is an alias
// (auto|firered|fullstop|punctuate-all|pcs) or a direct .gguf path; the model
// auto-downloads on first use. Pass "none"/""/NULL to unload. Restores
// punctuation on non-PnC backends (parakeet RNNT/CTC, etc.) that emit none.
// Returns 0 on success (incl. unload), -1 on bad handle, -2 if the requested
// model failed to load, -3 if punctuation support wasn't compiled in.
CA_EXPORT int crispasr_session_set_punc_model(crispasr_session* s, const char* punc_model) {
    if (!s)
        return -1;
        // Unload any currently-resident context first.
#ifdef CA_HAVE_FIREREDPUNC
    if (s->punc_ctx) {
        fireredpunc_free((fireredpunc_context*)s->punc_ctx);
        s->punc_ctx = nullptr;
    }
#endif
#ifdef CA_HAVE_PCS
    if (s->pcs_ctx) {
        pcs_free((pcs_context*)s->pcs_ctx);
        s->pcs_ctx = nullptr;
    }
#endif

    const crispasr_punc_spec spec = crispasr_resolve_punc_model(punc_model ? punc_model : "");
    if (spec.kind == crispasr_punc_kind::none)
        return 0; // unloaded / disabled

    std::string path = spec.direct_path;
    if (path.empty() && !spec.cache_filename.empty())
        path = crispasr_cache::ensure_cached_file(spec.cache_filename, spec.url, /*quiet=*/true, "crispasr[punc]", "");
    if (path.empty())
        return -2;

    if (spec.kind == crispasr_punc_kind::fireredpunc) {
#ifdef CA_HAVE_FIREREDPUNC
        s->punc_ctx = (void*)fireredpunc_init(path.c_str());
        return s->punc_ctx ? 0 : -2;
#else
        return -3;
#endif
    }
    if (spec.kind == crispasr_punc_kind::pcs) {
#ifdef CA_HAVE_PCS
        s->pcs_ctx = (void*)pcs_init(path.c_str());
        return s->pcs_ctx ? 0 : -2;
#else
        return -3;
#endif
    }
    return -2;
}

// Apply the session's resident punctuation model (if any) to every segment's
// text, in place. PCS takes precedence over FireRedPunc. Gated on
// `s->punctuation` so a caller that disabled punctuation still gets plain text.
static void apply_session_punc_model(crispasr_session* s, crispasr_session_result* r) {
    if (!s || !r || !s->punctuation)
        return;
    for (auto& seg : r->segments) {
        char* out = nullptr;
#ifdef CA_HAVE_PCS
        if (s->pcs_ctx)
            out = pcs_process((pcs_context*)s->pcs_ctx, seg.text.c_str());
#endif
#ifdef CA_HAVE_FIREREDPUNC
        if (!out && s->punc_ctx)
            out = fireredpunc_process((fireredpunc_context*)s->punc_ctx, seg.text.c_str());
#endif
        if (out) {
            seg.text = out;
            free(out);
        }
    }
}

// Sticky --translate toggle (whisper). For canary/cohere/voxtral the
// equivalent is set_target_language() ≠ source. Default false.
CA_EXPORT int crispasr_session_set_translate(crispasr_session* s, int enable) {
    if (!s)
        return -1;
    s->translate = (enable != 0);
    return 0;
}

// Sticky audio Q&A prompt for instruct-tuned audio-LLM backends
// (granite / voxtral / voxtral4b / qwen3-asr / glm-asr / gemma4-e2b /
// mimo-asr). Pass an empty string to clear and resume verbatim
// transcription. Other backends ignore — set is cheap so we don't error.
CA_EXPORT int crispasr_session_set_ask(crispasr_session* s, const char* prompt) {
    if (!s)
        return -1;
    s->ask = prompt ? prompt : "";
    return 0;
}

// Set decoder temperature on backends that expose runtime control:
// canary, cohere, parakeet, moonshine. Other backends silently no-op.
// `seed` is used by the temperature-sampling RNG; pass 0 for time-based.
CA_EXPORT int crispasr_session_set_temperature(crispasr_session* s, float temperature, uint64_t seed) {
    if (!s)
        return -1;
    s->temperature = temperature;
    s->seed = seed;
    int touched = 0;
#ifdef CA_HAVE_BT2_TTS
    if (s->bt2_ctx) {
        breeze_tts_2_set_temperature(s->bt2_ctx, temperature);
        breeze_tts_2_set_seed(s->bt2_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_MIOTTS
    if (s->miotts_ctx) {
        miotts_set_temperature(s->miotts_ctx, temperature);
        miotts_set_seed(s->miotts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_ZONOS3
    if (s->zonos3_ctx) {
        zonos3_tts_set_temperature(s->zonos3_ctx, temperature);
        zonos3_tts_set_seed(s->zonos3_ctx, (uint32_t)seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_ARKTTS
    if (s->arktts_ctx) {
        arktts_set_temperature(s->arktts_ctx, temperature);
        arktts_set_seed(s->arktts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_CANARY
    if (s->canary_ctx) {
        canary_set_temperature(s->canary_ctx, temperature, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_CANARY_QWEN
    if (s->canary_qwen_ctx) {
        canary_qwen_set_temperature(s->canary_qwen_ctx, temperature, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_COHERE
    if (s->cohere_ctx) {
        cohere_set_temperature(s->cohere_ctx, temperature, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_PARAKEET
    if (s->parakeet_ctx) {
        parakeet_set_temperature(s->parakeet_ctx, temperature, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_MOONSHINE
    if (s->moonshine_ctx) {
        // moonshine's setter takes (ctx, temperature) — no seed parameter.
        moonshine_set_temperature((moonshine_context*)s->moonshine_ctx, temperature);
        touched++;
    }
#endif
#ifdef CA_HAVE_ORPHEUS
    if (s->orpheus_ctx) {
        // Orpheus AR sampler reads ctx->params.temperature on every
        // sample; the runtime setter (added 2026-05) just mutates it.
        // No seed argument — orpheus uses its own RNG bound at init.
        orpheus_set_temperature((orpheus_context*)s->orpheus_ctx, temperature);
        (void)seed;
        touched++;
    }
#endif
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx) {
        chatterbox_set_temperature((chatterbox_context*)s->chatterbox_ctx, temperature);
        (void)seed;
        touched++;
    }
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        tada_set_temperature(s->tada_ctx, temperature);
        touched++;
    }
#endif
#ifdef CA_HAVE_OUTETTS
    if (s->outetts_ctx) {
        outetts_set_temperature(s->outetts_ctx, temperature);
        outetts_set_seed(s->outetts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_CSM
    if (s->csm_tts_ctx) {
        csm_tts_set_temperature(s->csm_tts_ctx, temperature);
        csm_tts_set_seed(s->csm_tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_DIA
    if (s->dia_tts_ctx) {
        dia_tts_set_temperature(s->dia_tts_ctx, temperature);
        dia_tts_set_seed(s->dia_tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_POCKET
    if (s->pocket_tts_ctx) {
        pocket_tts_set_temperature(s->pocket_tts_ctx, temperature);
        pocket_tts_set_seed(s->pocket_tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_POKKA
    if (s->pokka_tts_ctx) {
        pokka_tts_set_temperature(s->pokka_tts_ctx, temperature);
        pokka_tts_set_seed(s->pokka_tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_BARK
    if (s->bark_ctx) {
        bark_set_temperature_semantic(s->bark_ctx, temperature);
        bark_set_temperature_coarse(s->bark_ctx, temperature);
        bark_set_temperature_fine(s->bark_ctx, std::min(temperature, 0.5f));
        bark_set_seed(s->bark_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_PARLER_TTS
    if (s->parler_tts_ctx) {
        parler_tts_set_temperature(s->parler_tts_ctx, temperature > 0.0f ? temperature : 1.0f);
        touched++;
    }
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx) {
        // qwen3-tts's code-predictor sampler reads cparams.temperature
        // on every step (after the 0.6.2 wiring); 0.0 means "use the
        // upstream 0.9 default" — pass any other value to override.
        qwen3_tts_set_temperature((qwen3_tts_context*)s->qwen3_tts_ctx, temperature);
        (void)seed;
        touched++;
    }
#endif
#ifdef CA_HAVE_ZONOS
    if (s->zonos_ctx) {
        zonos_tts_set_temperature(s->zonos_ctx, temperature);
        touched++;
    }
#endif
#ifdef CA_HAVE_MOSS_DIARIZE
    if (s->moss_diarize_ctx)
        touched++; // read at transcribe time (#564)
#endif
    return touched > 0 ? 0 : -2;
}

// Set the seed for sampling-capable TTS backends. Unsupported backends
// silently no-op (rc=-2).
CA_EXPORT int crispasr_session_set_tts_seed(crispasr_session* s, uint64_t seed) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_TINY_VOCA
    if (s->tiny_voca_ctx) {
        tiny_voca_set_seed(s->tiny_voca_ctx, (uint32_t)seed);
        return 0;
    }
#endif
#ifdef CA_HAVE_BT2_TTS
    if (s->bt2_ctx) {
        breeze_tts_2_set_seed(s->bt2_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_MIOTTS
    if (s->miotts_ctx) {
        miotts_set_seed(s->miotts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_ZONOS3
    if (s->zonos3_ctx) {
        zonos3_tts_set_seed(s->zonos3_ctx, (uint32_t)seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_ARKTTS
    if (s->arktts_ctx) {
        arktts_set_seed(s->arktts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_VOXTRAL_TTS
    if (s->voxtral_tts_ctx) {
        voxtral_tts_set_seed(s->voxtral_tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_FIREREDTTS3
    if (s->fireredtts3_ctx) {
        fireredtts3_tts_set_seed(s->fireredtts3_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx) {
        chatterbox_set_seed((chatterbox_context*)s->chatterbox_ctx, (uint32_t)seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        tada_set_seed(s->tada_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_OUTETTS
    if (s->outetts_ctx) {
        outetts_set_seed(s->outetts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_CSM
    if (s->csm_tts_ctx) {
        csm_tts_set_seed(s->csm_tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_DIA
    if (s->dia_tts_ctx) {
        dia_tts_set_seed(s->dia_tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_POCKET
    if (s->pocket_tts_ctx) {
        pocket_tts_set_seed(s->pocket_tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_POKKA
    if (s->pokka_tts_ctx) {
        pokka_tts_set_seed(s->pokka_tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_BARK
    if (s->bark_ctx) {
        bark_set_seed(s->bark_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_PARLER_TTS
    if (s->parler_tts_ctx) {
        parler_tts_set_seed(s->parler_tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_SPEECHT5
    if (s->speecht5_ctx) {
        speecht5_tts_set_seed(s->speecht5_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_ctx) {
        vibevoice_set_seed((vibevoice_context*)s->vibevoice_ctx, (uint32_t)seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_KUGELAUDIO
    if (s->kugelaudio_ctx) {
        kugelaudio_set_seed(s->kugelaudio_ctx, (uint32_t)seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_QWEN3_TTS
    if (s->qwen3_tts_ctx) {
        qwen3_tts_set_seed((qwen3_tts_context*)s->qwen3_tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_MOSS_TTS
    if (s->moss_tts_ctx) {
        moss_tts_set_seed(s->moss_tts_ctx, (uint32_t)seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_MOSS_TTS_LOCAL
    if (s->moss_tts_local_ctx) {
        moss_tts_local_set_seed(s->moss_tts_local_ctx, (uint32_t)seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_OMNIVOICE
    if (s->omnivoice_ctx) {
        omnivoice_set_seed(s->omnivoice_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_ORPHEUS
    if (s->orpheus_ctx) {
        orpheus_set_seed((orpheus_context*)s->orpheus_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_VOXCPM2
    if (s->voxcpm2_ctx) {
        voxcpm2_set_seed((voxcpm2_context*)s->voxcpm2_ctx, (uint32_t)seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_COSYVOICE3
    if (s->cosyvoice3_ctx) {
        cosyvoice3_tts_set_seed(s->cosyvoice3_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_INDEXTTS
    if (s->indextts_ctx) {
        indextts_set_seed((indextts_context*)s->indextts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_F5TTS
    if (s->f5tts_ctx) {
        f5_tts_set_seed(s->f5tts_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_IRODORI_TTS
    if (s->irodori_ctx) {
        irodori_tts_set_seed(s->irodori_ctx, seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_SUPERTONIC
    if (s->supertonic_ctx) {
        supertonic_set_seed(s->supertonic_ctx, (uint64_t)seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_MELOTTS
    if (s->melotts_ctx) {
        melotts_set_seed(s->melotts_ctx, (uint32_t)seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_MOSS_AUDIO
    if (s->moss_audio_ctx) {
        moss_audio_set_seed(s->moss_audio_ctx, (uint32_t)seed);
        touched++;
    }
#endif
#ifdef CA_HAVE_ZONOS
    if (s->zonos_ctx) {
        zonos_tts_set_seed(s->zonos_ctx, seed);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// ─────────────────────────────────────────────────────────────────
// CrispASR 0.6.1 parity additions — TTS sampling knobs reachable at
// runtime so the CrisperWeaver Synthesize screen can drive them
// without reopening the session per setting change.
// ─────────────────────────────────────────────────────────────────

// Set the diffusion / CFM step count for diffusion-based TTS
// backends. Each supported backend reads the updated setting on its next
// synthesis call. Unsupported backends return rc=-2.
CA_EXPORT int crispasr_session_set_tts_steps(crispasr_session* s, int steps) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_VOXCPM2
    if (s->voxcpm2_ctx) {
        voxcpm2_set_inference_steps((voxcpm2_context*)s->voxcpm2_ctx, steps);
        touched++;
    }
#endif
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx) {
        chatterbox_set_cfm_steps((chatterbox_context*)s->chatterbox_ctx, steps);
        touched++;
    }
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_ctx) {
        // VibeVoice's DPM-Solver++ step count — read on every
        // synthesize() call, so post-init mutation changes the next
        // call's schedule density.
        vibevoice_set_tts_steps((vibevoice_context*)s->vibevoice_ctx, steps);
        touched++;
    }
#endif
#ifdef CA_HAVE_KUGELAUDIO
    if (s->kugelaudio_ctx) {
        kugelaudio_set_tts_steps(s->kugelaudio_ctx, steps);
        touched++;
    }
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        // TADA flow-matching ODE steps (Python num_flow_matching_steps). The
        // reporter's "quick and dirty" vs "slow and accurate" lever (#197) —
        // more steps trade speed for acoustic fidelity. Read per synthesize().
        tada_set_num_fm_steps(s->tada_ctx, steps);
        touched++;
    }
#endif
#ifdef CA_HAVE_IRODORI_TTS
    if (s->irodori_ctx) {
        // Irodori flow-matching Euler ODE step count (default 40). Read live per
        // synthesize(), so mutation changes the next call's diffusion density (#241).
        irodori_tts_set_ode_steps(s->irodori_ctx, steps);
        touched++;
    }
#endif
#ifdef CA_HAVE_SUPERTONIC
    if (s->supertonic_ctx) {
        // Supertonic-3 flow-matching Euler step count (default 8; each step is
        // two vector-field passes because CFG is inside the update).
        supertonic_set_total_steps(s->supertonic_ctx, steps);
        touched++;
    }
#endif
#ifdef CA_HAVE_OMNIVOICE
    if (s->omnivoice_ctx) {
        // OmniVoice masked-iterative (diffusion) step count (default 32). stage0
        // cost = steps × 2 backbone forwards, so this is its dominant speed lever
        // — ASR-clean down to ~16. Read live per synthesize() (#254).
        omnivoice_set_num_steps(s->omnivoice_ctx, steps);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// TTS CFG guidance scale. Honoured by vibevoice (0 = model default:
// 1.3 base / 3.0 realtime; upstream's realtime demo uses 1.5).
// Spontaneous BGM onsets are documented VibeVoice model behavior —
// lowering cfg or changing the seed re-rolls them. bt2-tts applies it
// to requests that carry an instruction (default 1.0, upstream suggests
// 4). Other TTS backends no-op (rc=-2).
CA_EXPORT int crispasr_session_set_tts_cfg_scale(crispasr_session* s, float scale) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_ctx) {
        vibevoice_set_cfg_scale((vibevoice_context*)s->vibevoice_ctx, scale);
        touched++;
    }
#endif
#ifdef CA_HAVE_IRODORI_TTS
    if (s->irodori_ctx) {
        // Maps to Irodori's (primary) text CFG scale (default 3.0). The separate
        // speaker CFG (default 5.0) is reachable only via the CLI env override
        // CRISPASR_IRODORI_CFG_SPEAKER — the single generic knob can't carry it (#241).
        irodori_tts_set_cfg_scale_text(s->irodori_ctx, scale);
        touched++;
    }
#endif
#ifdef CA_HAVE_BT2_TTS
    // Only acts on a request that carries an instruction; 1.0 is unguided.
    if (s->bt2_ctx) {
        s->bt2_cfg_scale = scale;
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// Number of flow-matching timing candidates ranked per token (TADA). Higher
// = more reliable multilingual timing, higher cost. Returns 0 on success,
// -1 if session is null, -2 if no backend supports it.
CA_EXPORT int crispasr_session_set_tts_num_candidates(crispasr_session* s, int n) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        tada_set_num_candidates(s->tada_ctx, n);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// G2P dictionary source: "olaph" (MIT), "open-dict" (CC-BY-SA), or file path.
// Applies to piper + kokoro backends. Returns 0 on success, -1 if session
// is null, -2 if no TTS backend is active.
CA_EXPORT int crispasr_session_set_g2p_dict(crispasr_session* s, const char* source) {
    if (!s)
        return -1;
    // piper_tts_set_g2p_dict is process-global (not per-context) so call
    // it unconditionally — it affects the next phonemize_builtin() call.
    piper_tts_set_g2p_dict(source);
    return 0;
}

// Set the top-p nucleus-sampling threshold. Honoured by chatterbox, tada, dia, orpheus and moss-diarize.
CA_EXPORT int crispasr_session_set_top_p(crispasr_session* s, float top_p) {
    if (!s)
        return -1;
    s->top_p = top_p;
    int touched = 0;
#ifdef CA_HAVE_MOSS_DIARIZE
    if (s->moss_diarize_ctx)
        touched++; // read at transcribe time (#564)
#endif
#ifdef CA_HAVE_DIA
    if (s->dia_tts_ctx) {
        dia_tts_set_top_p(s->dia_tts_ctx, top_p);
        touched++;
    }
#endif
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx) {
        chatterbox_set_top_p((chatterbox_context*)s->chatterbox_ctx, top_p);
        touched++;
    }
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        tada_set_top_p(s->tada_ctx, top_p);
        touched++;
    }
#endif
#ifdef CA_HAVE_ORPHEUS
    if (s->orpheus_ctx) {
        orpheus_set_top_p(s->orpheus_ctx, top_p);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// Set the min-p sampling threshold. Honoured by chatterbox.
CA_EXPORT int crispasr_session_set_min_p(crispasr_session* s, float min_p) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx) {
        chatterbox_set_min_p((chatterbox_context*)s->chatterbox_ctx, min_p);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// Set the repetition penalty (1.0 = no penalty). Honoured by
// chatterbox, tada, orpheus and moss-diarize.
CA_EXPORT int crispasr_session_set_repetition_penalty(crispasr_session* s, float r) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx) {
        chatterbox_set_repetition_penalty((chatterbox_context*)s->chatterbox_ctx, r);
        touched++;
    }
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        tada_set_repetition_penalty(s->tada_ctx, r);
        touched++;
    }
#endif
#ifdef CA_HAVE_MOSS_DIARIZE
    if (s->moss_diarize_ctx) {
        moss_diarize_set_repetition_penalty(s->moss_diarize_ctx, r);
        touched++;
    }
#endif
#ifdef CA_HAVE_ORPHEUS
    if (s->orpheus_ctx) {
        orpheus_set_repetition_penalty(s->orpheus_ctx, r);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// Set the top-k sampling cutoff (0 = disabled). Honoured by tada, dia and moss-diarize.
CA_EXPORT int crispasr_session_set_top_k(crispasr_session* s, int top_k) {
    if (!s)
        return -1;
    s->top_k = top_k;
    int touched = 0;
#ifdef CA_HAVE_MOSS_DIARIZE
    if (s->moss_diarize_ctx)
        touched++; // read at transcribe time (#564)
#endif
#ifdef CA_HAVE_DIA
    if (s->dia_tts_ctx) {
        dia_tts_set_top_k(s->dia_tts_ctx, top_k);
        touched++;
    }
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        tada_set_top_k(s->tada_ctx, top_k);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// Enable/disable sampling (0 = greedy). Honoured by tada and moss-diarize.
CA_EXPORT int crispasr_session_set_do_sample(crispasr_session* s, int enable) {
    if (!s)
        return -1;
    s->do_sample = enable != 0 ? 1 : 0;
    int touched = 0;
#ifdef CA_HAVE_MOSS_DIARIZE
    if (s->moss_diarize_ctx)
        touched++; // read at transcribe time (#564)
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        tada_set_do_sample(s->tada_ctx, enable != 0);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// Set the classifier-free-guidance weight (chatterbox). 0 disables
// CFG; 0.5 is the upstream default; values up to 2.0 amplify the
// conditional path.
CA_EXPORT int crispasr_session_set_cfg_weight(crispasr_session* s, float cfg_weight) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx) {
        chatterbox_set_cfg_weight((chatterbox_context*)s->chatterbox_ctx, cfg_weight);
        s->chatterbox_cfg_explicit = true;
        touched++;
    }
#endif
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        // TADA acoustic classifier-free-guidance scale (Python acoustic_cfg, #197).
        tada_set_acoustic_cfg(s->tada_ctx, cfg_weight);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// Set the TADA flow-matching noise temperature (Python noise_temp, default 0.9).
// Honoured by tada; other backends no-op. Returns 0 on success, -1 if session
// is null, -2 if no backend supports it.
CA_EXPORT int crispasr_session_set_tts_noise_temp(crispasr_session* s, float noise_temp) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_TADA
    if (s->tada_ctx) {
        tada_set_noise_temp(s->tada_ctx, noise_temp);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// Set the emotion-exaggeration scalar (chatterbox). 0.5 is the
// upstream default; raise for more dramatic delivery, lower for
// flat / monotone.
CA_EXPORT int crispasr_session_set_exaggeration(crispasr_session* s, float exaggeration) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx) {
        chatterbox_set_exaggeration((chatterbox_context*)s->chatterbox_ctx, exaggeration);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// Set the upper bound on speech tokens generated per synthesize call
// (chatterbox AR loop). Default 1000 ≈ 40 s of audio at 25 Hz codes.
// Raise for very long single-shot synth; lower to bound runaway
// hallucinations.
CA_EXPORT int crispasr_session_set_max_speech_tokens(crispasr_session* s, int n) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_CHATTERBOX
    if (s->chatterbox_ctx) {
        chatterbox_set_max_speech_tokens((chatterbox_context*)s->chatterbox_ctx, n);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// Issue #360: floor on generated audio length, the counterpart to
// set_max_speech_tokens. Reachable from the CLI (--tts-min-speech-tokens) and
// from /v1/audio/speech ("min_speech_tokens") since they landed, but never
// from the session ABI — so every binding was missing it while its `max`
// sibling was present, which is what the reporter noticed.
//
// UNITS: the backend's own AR decode step, NOT samples and NOT milliseconds.
// For the MOSS TTS backends that is one audio-codec frame, and the shipped
// models run the codec at sampling_rate / downsample_rate = 24000 / 1920 =
// 12.5 Hz, so one frame is 80 ms and n = 25 is a 2 s floor. Implemented by
// masking the audio-delay/end token until n frames have been emitted, so it
// bounds the DECODE, not the returned buffer.
//
// Returns -2 when the loaded backend has no such knob, like every other
// optional setter here.
CA_EXPORT int crispasr_session_set_min_speech_tokens(crispasr_session* s, int n) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_MOSS_TTS
    if (s->moss_tts_ctx) {
        s->tts_min_speech_tokens = n;
        touched++;
    }
#endif
#ifdef CA_HAVE_MOSS_TTS_LOCAL
    if (s->moss_tts_local_ctx) {
        s->tts_min_speech_tokens = n;
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

// Set the per-phoneme length-scale / speaking-rate scalar for TTS
// backends that have a duration model. Today only kokoro consumes
// it (PLAN #88). Other backends silently no-op (rc=-2). 1.0 =
// upstream default; >1.0 = slower / longer; <1.0 = faster / shorter.
// Clamped to [0.25, 4.0] inside the per-backend setter.
CA_EXPORT int crispasr_session_set_length_scale(crispasr_session* s, float scale) {
    if (!s)
        return -1;
    int touched = 0;
#ifdef CA_HAVE_KOKORO
    if (s->kokoro_ctx) {
        kokoro_set_length_scale((kokoro_context*)s->kokoro_ctx, scale);
        touched++;
    }
#endif
    return touched > 0 ? 0 : -2;
}

CA_EXPORT int crispasr_session_set_best_of(crispasr_session* s, int n) {
    if (!s)
        return -1;
    s->best_of = n > 0 ? n : 1;
    return 0;
}

static void session_apply_max_new_tokens(crispasr_session* s, int n) {
    if (!s)
        return;
    s->max_new_tokens = n > 0 ? n : 0;
#ifdef CA_HAVE_BT2_TTS
    if (s->bt2_ctx)
        breeze_tts_2_set_max_new_tokens(s->bt2_ctx, s->max_new_tokens);
#endif
#ifdef CRISPASR_HAS_ONNX
    if (s->moonshine_onnx_ctx)
        moonshine_onnx_set_max_new_tokens(s->moonshine_onnx_ctx, s->max_new_tokens);
#endif
#ifdef CA_HAVE_COHERE
    if (s->cohere_ctx)
        cohere_set_max_new_tokens(s->cohere_ctx, s->max_new_tokens);
#endif
#ifdef CA_HAVE_VIBEVOICE
    if (s->vibevoice_ctx)
        vibevoice_set_max_new_tokens(s->vibevoice_ctx, s->max_new_tokens);
#endif
#ifdef CA_HAVE_DIA
    if (s->dia_tts_ctx)
        dia_tts_set_max_tokens(s->dia_tts_ctx, s->max_new_tokens);
#endif
#ifdef CA_HAVE_ARKTTS
    if (s->arktts_ctx)
        arktts_set_max_new_tokens(s->arktts_ctx, s->max_new_tokens);
#endif
}

CA_EXPORT int crispasr_session_set_max_new_tokens(crispasr_session* s, int n) {
    if (!s)
        return -1;
    session_apply_max_new_tokens(s, n);
    return 0;
}

CA_EXPORT int crispasr_session_set_autochunk(crispasr_session* s, int enabled, int chunk_seconds) {
    if (!s)
        return -1;
    s->autochunk_enabled = enabled >= 0 ? (enabled != 0 ? 1 : 0) : -1;
    s->autochunk_seconds = chunk_seconds > 0 ? chunk_seconds : 0;
    return 0;
}

CA_EXPORT int crispasr_session_set_max_new_tokens_per_second(crispasr_session* s, float rate, int minimum) {
    if (!s)
        return -1;
    s->max_new_tokens_per_second = rate > 0.0f ? rate : 0.0f;
    s->max_new_tokens_min = minimum > 0 ? minimum : 0;
    return 0;
}

CA_EXPORT int crispasr_session_set_frequency_penalty(crispasr_session* s, float penalty) {
    if (!s)
        return -1;
    s->frequency_penalty = penalty > 0.0f ? penalty : 0.0f;
#ifdef CA_HAVE_COHERE
    if (s->cohere_ctx)
        cohere_set_frequency_penalty(s->cohere_ctx, s->frequency_penalty);
#endif
    return 0;
}

// §90 Sticky beam_size for beam-search sampling. > 1 activates beam search
// on 11 backends wired in transcribe_single:
//   whisper (native BEAM_SEARCH), qwen3-asr / granite / voxtral (replay via
//   core_beam_decode::run_with_probs), glm-asr / kyutai-stt / firered /
//   moonshine / omniasr (per-backend _set_beam_size setter),
//   canary / cohere (branched-KV AED beam via _set_beam_size),
//   funasr / gemma4-e2b / moonshine-streaming / m2m100 / t5 (§139).
// voxtral4b beam is CLI-adapter-only; session streaming path TBD.
// Silent no-op for CTC/NAR backends.
// Returns 0 on a non-null session; width <= 0 clamped to 1 (greedy).
CA_EXPORT int crispasr_session_set_beam_size(crispasr_session* s, int n) {
    if (!s)
        return -1;
    s->beam_size = n > 0 ? n : 1;
    s->beam_size_explicit = true;
    return 0;
}

CA_EXPORT int crispasr_session_set_return_logits(crispasr_session* s, int enable) {
    if (!s)
        return -1;
    s->return_logits = enable != 0;
    return 0;
}

// GBNF grammar-constrained sampling (whisper-only — wparams.grammar_rules
// has no analog on other backends today).
//
// Pass `gbnf_text == nullptr` (or empty) to disable grammar constraints
// and resume unconstrained decoding. Otherwise the GBNF source is parsed
// once at setter-time and the resulting whisper_grammar_element graph is
// stored on the session for reuse across every subsequent transcribe call.
//
// `root_rule` is the symbol name to start parsing from (typically "root");
// `penalty` is whisper's grammar_penalty scalar (the CLI default is 100.0).
//
// When grammar is active, the whisper transcribe path automatically
// switches to beam search (grammar-constrained sampling requires beam ≥ 2);
// a beam_size left at the default 1 gets bumped to 5.
//
// Return codes:
//    0 = grammar parsed and stored (or cleared, when text was empty)
//   -1 = null session
//   -2 = parse failed (invalid GBNF) or root_rule not found in parsed grammar
CA_EXPORT int crispasr_session_set_grammar_text(crispasr_session* s, const char* gbnf_text, const char* root_rule,
                                                float penalty) {
    if (!s)
        return -1;
    // Clear-grammar path: empty text disables grammar-constrained
    // sampling for subsequent transcribe calls.
    if (!gbnf_text || gbnf_text[0] == '\0') {
        s->grammar_text.clear();
        s->grammar_root_rule.clear();
        s->grammar_parsed = grammar_parser::parse_state{};
        s->grammar_rules_ptrs.clear();
        s->grammar_root_rule_id = 0;
        s->grammar_active = false;
        return 0;
    }
    // Parse the GBNF. The parser writes to stderr on syntax errors but
    // doesn't throw; we detect failure by checking the resulting
    // rules vector + symbol table.
    grammar_parser::parse_state parsed = grammar_parser::parse(gbnf_text);
    if (parsed.rules.empty()) {
        return -2;
    }
    const std::string root = (root_rule && root_rule[0]) ? root_rule : "root";
    auto it = parsed.symbol_ids.find(root);
    if (it == parsed.symbol_ids.end()) {
        return -2;
    }
    // Commit to the session. `c_rules()` materialises a fresh vector
    // of pointers into `parsed.rules`; both the vector and the
    // underlying rules must outlive the next transcribe call, which
    // is why both fields live on the session.
    s->grammar_text = gbnf_text;
    s->grammar_root_rule = root;
    s->grammar_parsed = std::move(parsed);
    s->grammar_rules_ptrs = s->grammar_parsed.c_rules();
    s->grammar_root_rule_id = it->second;
    s->grammar_penalty = penalty > 0.0f ? penalty : 100.0f;
    s->grammar_active = true;
    return 0;
}

// Strict grammar decoding (whisper only): forbid end-of-text until the
// grammar can be complete. Without it a constrained decode may stop
// mid-phrase. Sticky; applies to subsequent transcribe calls.
CA_EXPORT int crispasr_session_set_grammar_strict(crispasr_session* s, int strict) {
    if (!s)
        return -1;
    s->grammar_strict = strict != 0;
    return 0;
}

// Scores candidate transcripts of `pcm` (16 kHz mono): log P(text | audio)
// for each of `texts` (and, when out_n_tokens is not null, how many tokens
// each covers), teacher-forced, the audio encoded once — for picking
// the likeliest of a known set of phrases (e.g. the legal moves of a chess
// position) without the greedy commitment of grammar decoding. Whisper
// backend only (returns -10 for others). `language` may be null.
CA_EXPORT int crispasr_session_score_texts(crispasr_session* s, const float* pcm, int n_samples, const char* language,
                                           const char* initial_prompt, const char** texts, int n_texts,
                                           float* out_logprobs, int* out_n_tokens) {
    if (!s || !pcm || n_samples <= 0 || !texts || n_texts <= 0 || !out_logprobs)
        return -1;
    if (s->backend != "whisper" || !s->whisper_ctx)
        return -10;
    return whisper_score_texts(s->whisper_ctx, pcm, n_samples, language, initial_prompt, texts, n_texts, out_logprobs,
                               out_n_tokens, s->n_threads);
}

// Whisper decoder-fallback thresholds. All four are written into
// the session struct here and applied to wparams on every whisper
// transcribe dispatch. Non-whisper backends silently ignore — the
// fields have no analog in their wparams equivalent.
//
// Defaults from whisper_full_default_params (the values the
// session struct ships with):
//   entropy_thold     = 2.4f   (per-token entropy fallback trigger)
//   logprob_thold     = -1.0f  (avg-logprob fallback trigger)
//   no_speech_thold   = 0.6f   (silence detector cutoff)
//   temperature_inc   = 0.2f   (temperature step per fallback pass;
//                                0.0 disables fallback entirely =
//                                the CLI's `--no-fallback`)
//
// Caller passes whatever values they want — there's no "leave
// default" sentinel because every value in this set is a real
// float with meaningful semantics, not a presence flag.
CA_EXPORT int crispasr_session_set_fallback_thresholds(crispasr_session* s, float entropy_thold, float logprob_thold,
                                                       float no_speech_thold, float temperature_inc) {
    if (!s)
        return -1;
    s->entropy_thold = entropy_thold;
    s->logprob_thold = logprob_thold;
    s->no_speech_thold = no_speech_thold;
    // Clamp temperature_inc to [0, 1] — values outside that range
    // either disable fallback (= 0, fine) or cause the fallback
    // loop to never terminate in some versions of whisper.cpp.
    if (temperature_inc < 0.0f)
        temperature_inc = 0.0f;
    if (temperature_inc > 1.0f)
        temperature_inc = 1.0f;
    s->temperature_inc = temperature_inc;
    return 0;
}

// PLAN.md §W7. The session ABI reimplements every surface inline and does NOT
// call the CLI, so the preset has to land here too or bindings and the server
// get a knob the CLI has and they do not.
//
// Deliberately expressed in terms of the setter above rather than assigning the
// fields directly: the temperature_inc clamp is a real invariant and a second
// copy of it is a second place to forget it.
CA_EXPORT int crispasr_session_set_sensitivity(crispasr_session* s, const char* preset_name) {
    if (!s || !preset_name || !*preset_name)
        return -1;
    core_sensitivity::Preset p;
    if (!core_sensitivity::parse_preset(preset_name, p))
        return -2; // unknown name — never silently fall back to a default
    const auto t = core_sensitivity::preset(p);
    return crispasr_session_set_fallback_thresholds(s, t.entropy_thold, t.logprob_thold, t.no_speech_thold,
                                                    t.temperature_inc);
}

// Per-token top-N alternative-candidate capture (whisper greedy
// decode only). Writes the sticky value onto the session; the
// transcribe path forwards it into wparams.alt_n on every dispatch.
// 0 = off (the upstream default). Bumped beyond 5 is allowed but
// the UI caps at 5; greater values just cost more memory.
//
// Non-whisper backends silently ignore — none of the other engines'
// wparams equivalents have a runner-ups concept today (parakeet's
// hypothesis lattice is closest in shape but exposed via a
// different API).
CA_EXPORT int crispasr_session_set_alt_n(crispasr_session* s, int n) {
    if (!s)
        return -1;
    s->alt_n = n < 0 ? 0 : (n > 32 ? 32 : n);
    return 0;
}

// Whisper text-suppression + prompt-carry extras. All three map
// onto whisper_full_params fields with no analog on other
// backends, so this setter is whisper-only at apply time. The
// session struct holds the values and the transcribe path
// writes them into wparams on every dispatch.
//
// Defaults from whisper_full_default_params:
//   suppress_nst         = false  ("emit non-speech tokens like
//                                    [LAUGHTER], [MUSIC] when
//                                    whisper produces them")
//   suppress_regex       = ""     (no suppression)
//   carry_initial_prompt = false  ("only prepend initial_prompt
//                                    to the FIRST decode window")
//
// `suppress_regex` is copied into a std::string on the session;
// the caller can free their copy after this returns. Empty
// string clears any prior regex.
CA_EXPORT int crispasr_session_set_whisper_decode_extras(crispasr_session* s, int suppress_nst,
                                                         const char* suppress_regex, int carry_initial_prompt) {
    if (!s)
        return -1;
    s->whisper_suppress_nst = suppress_nst != 0;
    s->whisper_carry_initial_prompt = carry_initial_prompt != 0;
    s->whisper_suppress_regex = suppress_regex ? suppress_regex : "";
    return 0;
}

// Auto-detect spoken language on raw 16 kHz mono PCM. Wraps the
// standalone crispasr_detect_language() from src/crispasr_lid.h so
// wrappers can invoke LID via their session handle.
//
// `lid_model_path` is the LID GGUF (whisper-tiny for the whisper
// method, silero-lid for silero). `method`: 0=Whisper, 1=Silero,
// 2=Firered, 3=Ecapa.
//
// `out_lang` receives a NUL-terminated ISO 639-1 code; `out_lang_cap`
// must be ≥ 8. `out_prob` (optional) gets the model's confidence.
//
// Returns 0 on success, -1 on null args / buffer too small, -2 if LID
// failed.
CA_EXPORT int crispasr_session_detect_language(crispasr_session* s, const float* pcm, int n_samples,
                                               const char* lid_model_path, int method, char* out_lang, int out_lang_cap,
                                               float* out_prob) {
    if (!s || !pcm || n_samples <= 0 || !lid_model_path || !out_lang || out_lang_cap < 8)
        return -1;
    CrispasrLidOptions opts;
    opts.n_threads = s->n_threads;
    opts.model_path = lid_model_path;
    opts.method = (CrispasrLidMethod)method;
    CrispasrLidResult lid_out;
    if (!::crispasr_detect_language(pcm, n_samples, opts, lid_out) || lid_out.lang_code.empty())
        return -2;
    if ((int)lid_out.lang_code.size() + 1 > out_lang_cap)
        return -1;
    std::memcpy(out_lang, lid_out.lang_code.data(), lid_out.lang_code.size());
    out_lang[lid_out.lang_code.size()] = '\0';
    if (out_prob)
        *out_prob = lid_out.confidence;
    return 0;
}

// =========================================================================
// Speaker verification — TitaNet + speaker profile DB
// =========================================================================

#ifdef CA_HAVE_TITANET

CA_EXPORT void* crispasr_titanet_init(const char* model_path, int32_t n_threads) {
    return (void*)titanet_init(model_path, n_threads);
}

CA_EXPORT void crispasr_titanet_free(void* ctx) {
    titanet_free((struct titanet_context*)ctx);
}

// Extract speaker embedding from PCM. Returns embedding dimension (192) on
// success, 0 on error. `out` must hold at least 192 floats.
CA_EXPORT int32_t crispasr_titanet_embed(void* ctx, const float* pcm_16k, int32_t n_samples, float* out) {
    return (int32_t)titanet_embed((struct titanet_context*)ctx, pcm_16k, n_samples, out);
}

CA_EXPORT float crispasr_titanet_cosine_sim(const float* a, const float* b, int32_t dim) {
    return titanet_cosine_sim(a, b, dim);
}

// Open a speaker profile db for CLOSED-ROSTER matching (issue #266).
// `expected_names_csv` is the comma-separated list of enrolled participants
// the caller asserts are present in the audio being processed — the loaded
// db is narrowed to exactly those profiles. `consent_attested` affirms a
// lawful basis + explicit consent from every enrolled person (GDPR Art. 9).
// Returns NULL unless both are provided: there is deliberately no
// open-ended "identify anyone in the db" mode (EU AI Act, Annex III 1(a)).
CA_EXPORT void* crispasr_speaker_db_open(const char* dir_path, const char* expected_names_csv,
                                         int32_t consent_attested) {
    if (!consent_attested) {
        fprintf(stderr, "crispasr: speaker_db_open refused: matching named voiceprints is biometric\n"
                        "  identification (GDPR Art. 9); pass consent_attested=1 only with a lawful basis\n"
                        "  and explicit consent from every enrolled person\n");
        return nullptr;
    }
    if (!expected_names_csv || !*expected_names_csv) {
        fprintf(stderr, "crispasr: speaker_db_open refused: a closed roster of claimed participants is\n"
                        "  required (expected_names_csv, e.g. \"Alice,Bob\"); open 1:N identification is\n"
                        "  deliberately unsupported\n");
        return nullptr;
    }
    speaker_db* db = speaker_db_load(dir_path);
    if (db)
        speaker_db_retain(db, expected_names_csv);
    return (void*)db;
}

// Legacy open-1:N entry point — removed (issue #266). Kept as a symbol so
// old callers fail loudly at runtime instead of at link time.
CA_EXPORT void* crispasr_speaker_db_load(const char* dir_path) {
    (void)dir_path;
    fprintf(stderr, "crispasr: crispasr_speaker_db_load was removed (#266): open 1:N identification is\n"
                    "  unsupported. Use crispasr_speaker_db_open(dir, expected_names_csv, consent_attested)\n");
    return nullptr;
}

CA_EXPORT void crispasr_speaker_db_free(void* db) {
    speaker_db_free((struct speaker_db*)db);
}

CA_EXPORT int32_t crispasr_speaker_db_count(const void* db) {
    return (int32_t)speaker_db_count((const struct speaker_db*)db);
}

// Match embedding against speaker DB. Writes the speaker name into
// `out_name` (up to `out_cap` bytes including NUL). Returns cosine
// similarity score on match, or a negative value if no match.
CA_EXPORT float crispasr_speaker_db_match(const void* db, const float* embedding, int32_t dim, float threshold,
                                          char* out_name, int32_t out_cap) {
    float score = -1.0f;
    const char* name = speaker_db_match((const struct speaker_db*)db, embedding, dim, threshold, &score);
    if (name && out_name && out_cap > 0) {
        int len = (int)std::strlen(name);
        if (len >= out_cap)
            len = out_cap - 1;
        std::memcpy(out_name, name, len);
        out_name[len] = '\0';
    }
    return name ? score : -1.0f;
}

// Enroll with an explicit consent attestation (issue #266). Refuses (rc=2)
// unless `consent_attested` is non-zero; the attestation + timestamp are
// recorded in the v2 .spkr profile as an audit trail.
CA_EXPORT int32_t crispasr_speaker_db_enroll2(const char* dir_path, const char* name, const float* embedding,
                                              int32_t dim, int32_t consent_attested) {
    if (!consent_attested)
        return 2;
    return speaker_db_enroll(dir_path, name, embedding, dim, /*consent_attested=*/true) ? 0 : 1;
}

// Enroll through an OPEN handle (writes the .spkr AND updates the handle's
// in-memory profiles, honouring a retained roster — see speaker_db.h).
// rc: 0 = enrolled and matchable on this handle; 1 = write failed;
// 2 = consent refused; 3 = written to disk but outside this handle's
// retained roster (reopen with the name claimed to match against it).
CA_EXPORT int32_t crispasr_speaker_db_enroll_into(void* db, const char* name, const float* embedding, int32_t dim,
                                                  int32_t consent_attested) {
    if (!consent_attested)
        return 2;
    auto* sdb = (struct speaker_db*)db;
    const int32_t before = (int32_t)speaker_db_count(sdb);
    if (!speaker_db_enroll_into(sdb, name, embedding, dim, /*consent_attested=*/true))
        return 1;
    // Distinguish "matchable now" from "on disk only" so bindings can
    // surface the roster note instead of a silent non-match later.
    const int32_t after = (int32_t)speaker_db_count(sdb);
    if (after == before) {
        // Not added: either it replaced an existing profile (matchable —
        // fine) or the roster excluded it. Probe by name.
        for (int32_t i = 0; i < after; i++) {
            const char* n = speaker_db_name(sdb, i);
            if (n && std::strcmp(n, name) == 0)
                return 0;
        }
        return 3;
    }
    return 0;
}

// Legacy ungated enrollment — removed (issue #266); fails loudly at runtime.
CA_EXPORT int32_t crispasr_speaker_db_enroll(const char* dir_path, const char* name, const float* embedding,
                                             int32_t dim) {
    (void)dir_path;
    (void)name;
    (void)embedding;
    (void)dim;
    fprintf(stderr, "crispasr: crispasr_speaker_db_enroll was removed (#266): enrollment requires a consent\n"
                    "  attestation. Use crispasr_speaker_db_enroll2(dir, name, emb, dim, consent_attested)\n");
    return 2;
}

#endif // CA_HAVE_TITANET

// =========================================================================
// Pluggable speaker embedder, agglomerative clustering, and pyannote-seg
// cache (issue #107 P6 — pipeline primitives so every language binding
// can compose the same diarize flow the CLI does).
// =========================================================================

// ---- pluggable embedder ----
// `model_spec` accepts "auto", "titanet", "indextts", "indextts-bigvgan",
// "ecapa", or a path to a `.gguf`. Returns an opaque handle, or null on
// failure. See crispasr_speaker_embedder.h for the dispatch rules.
CA_EXPORT void* crispasr_speaker_embedder_make_abi(const char* model_spec, int32_t n_threads, const char* cache_dir) {
    if (!model_spec)
        return nullptr;
    auto p =
        crispasr_make_speaker_embedder(std::string(model_spec), n_threads, cache_dir ? std::string(cache_dir) : "");
    return p.release(); // ownership transfers to the caller via free_abi
}

CA_EXPORT void crispasr_speaker_embedder_free_abi(void* embedder) {
    if (embedder)
        delete static_cast<CrispasrSpeakerEmbedder*>(embedder);
}

CA_EXPORT int32_t crispasr_speaker_embedder_dim_abi(const void* embedder) {
    if (!embedder)
        return 0;
    return static_cast<const CrispasrSpeakerEmbedder*>(embedder)->dim();
}

// Embed one mono 16 kHz PCM range. `out` must hold at least dim() floats.
// Returns 1 on success, 0 on failure (e.g. clip too short for the model).
CA_EXPORT int32_t crispasr_speaker_embedder_embed_abi(void* embedder, const float* pcm_16k, int32_t n_samples,
                                                      float* out) {
    if (!embedder || !pcm_16k || n_samples <= 0 || !out)
        return 0;
    return static_cast<CrispasrSpeakerEmbedder*>(embedder)->embed(pcm_16k, n_samples, out) ? 1 : 0;
}

CA_EXPORT const char* crispasr_speaker_embedder_name_abi(const void* embedder) {
    if (!embedder)
        return "";
    return static_cast<const CrispasrSpeakerEmbedder*>(embedder)->name();
}

// ---- agglomerative cosine clustering ----
// Pure arithmetic. `embeddings` is a row-major n×dim buffer of (ideally
// L2-normalized) speaker embeddings; `labels_out` is filled with one
// cluster ID per input in [0, k). Returns the number of clusters k, or
// -1 on invalid args.
CA_EXPORT int32_t crispasr_speaker_cluster_abi(const float* embeddings, int32_t n, int32_t dim, float merge_threshold,
                                               int32_t max_speakers, int32_t* labels_out) {
    if (!embeddings || n <= 0 || dim <= 0 || !labels_out)
        return -1;
    std::vector<float> e(embeddings, embeddings + (size_t)n * (size_t)dim);
    auto labels = crispasr_agglomerative_cluster(e, n, dim, merge_threshold, max_speakers);
    int max_label = -1;
    for (int i = 0; i < n; i++) {
        labels_out[i] = (int32_t)labels[i];
        if (labels[i] > max_label)
            max_label = labels[i];
    }
    return max_label + 1; // total cluster count (0 means none assigned)
}

// ---- pyannote-seg cache ----
// Pre-compute pyannote-seg posteriors over the FULL audio buffer once,
// then apply them to per-segment scoring with stable local track IDs.
// The cache is opaque; callers free it with the matching _free_abi.
//
// Returns null on model-load failure or empty audio.
struct crispasr_pyannote_cache_abi {
    std::vector<float> log_probs;
    int T = 0;
    double frame_dur_s = 0.0;
};

CA_EXPORT void* crispasr_pyannote_cache_compute_abi(const float* full_audio, int32_t n_samples, const char* model_path,
                                                    int32_t n_threads) {
    if (!full_audio || n_samples <= 0 || !model_path || !*model_path)
        return nullptr;
    pyannote_seg_context* pctx = pyannote_seg_init(model_path, n_threads > 0 ? n_threads : 4);
    if (!pctx)
        return nullptr;
    int T = 0;
    float* probs = pyannote_seg_run(pctx, full_audio, n_samples, &T);
    pyannote_seg_free(pctx);
    if (!probs || T <= 0) {
        if (probs)
            std::free(probs);
        return nullptr;
    }
    auto* cache = new crispasr_pyannote_cache_abi();
    cache->log_probs.assign(probs, probs + (size_t)T * 7);
    cache->T = T;
    cache->frame_dur_s = 270.0 / 16000.0;
    std::free(probs);
    return cache;
}

CA_EXPORT void crispasr_pyannote_cache_free_abi(void* cache) {
    if (cache)
        delete static_cast<crispasr_pyannote_cache_abi*>(cache);
}

// Score segs against a precomputed pyannote cache. Each seg's `speaker`
// is set to 0/1/2 (local pyannote-seg track index) or -1 for silence.
// `slice_t0_cs` is the absolute centisecond at which the cache buffer
// starts (usually 0 — the cache covers the whole input audio).
//
// Returns 0 on success, -1 on invalid args.
CA_EXPORT int32_t crispasr_pyannote_cache_apply_abi(const void* cache, int64_t slice_t0_cs,
                                                    crispasr_diarize_seg_abi* segs, int32_t n_segs) {
    if (!cache || !segs || n_segs <= 0)
        return -1;
    const auto* c = static_cast<const crispasr_pyannote_cache_abi*>(cache);
    std::vector<CrispasrDiarizeSegment> lib_segs;
    lib_segs.reserve(n_segs);
    for (int i = 0; i < n_segs; i++)
        lib_segs.push_back({segs[i].t0_cs, segs[i].t1_cs, segs[i].speaker});
    crispasr_diarize_internal::assign_speakers_from_log_posteriors(c->log_probs.data(), c->T, c->frame_dur_s,
                                                                   slice_t0_cs, lib_segs);
    for (int i = 0; i < n_segs; i++)
        segs[i].speaker = lib_segs[i].speaker;
    return 0;
}
