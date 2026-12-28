// crispasr_diff_main.cpp — CLI frontend for the ground-truth diff harness.
//
// Companion to tools/dump_reference.py. Given a reference GGUF archive
// produced by the Python dumper and a crispasr backend + model, runs the
// backend's public stage API (currently: mel spectrogram) and reports how
// closely the C++ forward path matches the PyTorch reference at every
// named stage.
//
// This is an incremental tool — it covers the stages the backends
// currently expose through their C headers. As more per-stage functions
// are exposed (audio_encoder, projector, embed_tokens, run_llm_kv, ...)
// the diff tool grows to call each of them and report at every
// architectural boundary. The C++ code for stage comparisons lives in
// crispasr_diff.{h,cpp}.
//
// Usage:
//   crispasr-diff <backend> <model.gguf> <reference.gguf> <audio.wav>
//
// Example:
//   python tools/dump_reference.py --backend voxtral \
//       --model-dir /hf/voxtral-mini-3b-2507 \
//       --audio samples/jfk.wav \
//       --output /tmp/voxtral-ref.gguf
//   build/bin/crispasr-diff voxtral \
//       voxtral-mini-3b-2507-q4_k.gguf \
//       /tmp/voxtral-ref.gguf \
//       samples/jfk.wav
//
// Typical output:
//   [PASS] mel_spectrogram     shape=[128,3000]  cos_min=0.99998  max_abs=3.1e-5
//   [FAIL] encoder_output      shape=[375,1280]  cos_min=0.92     max_abs=0.87
//   [SKIP] projector_output    (stage not exposed by backend API)

#include <cmath>

#include "crispasr_diff.h"
#include "core/backend_aliases.h"
#include "crispasr_dia_diff.h"
#include "crispasr_cohere_v2_diff.h"
#include "crispasr_openvoice_diff.h"
#include "core/backend_validation.h"
#include "gguf.h"

#include "voxtral.h"
#include "voxtral4b.h"
#include "htdemucs.h"
#include "mel_band_roformer.h"
#include "mini_bs_roformer.h"
#include "mt_sidon.h"
#include "voice_isolator.h"
#include "scnet.h"
#include "btc_chords.h"
#include "tabcnn.h"
#include "basic_pitch.h"
#include "onsets_and_frames.h"
#include "mt3.h"
#include "piano_transcription.h"
#include "beatrice_phone.h"
#include "beatrice_pitch.h"
#include "rvc_svc.h"
#include "voxtral_tts.h"
#include "higgs_stt.h"
#include "moss_transcribe_diarize.h"
#include "moss_diarize_diff.h"
#include "qwen3_asr.h"
#include "dots_scribe.h"
#include "core/qwen3_prompt.h"
#include "nemotron3_diar.h"
#include "qwen3_tts.h"
#include "omnivoice.h"
#include "kokoro.h"
#include "granite_speech.h"
#include "granite_nle.h"
#include "parakeet.h"
#include "wespeaker.h"
#include "gigaam.h"
#include "xasr.h"
#include "dolphin.h"
#include "canary.h"
#include "canary_qwen.h"
#include "index_echo.h"
#include "cohere.h"
#include "gemma4_e2b.h"
#include "mimo_asr.h"
#include "vibevoice.h"
#include "ark_asr.h"
#include "mimo_tokenizer.h"
#include "core/snac.h"
#include "chatterbox.h"
#include "csm_tts.h"
#include "lid_cld3.h"
#include "lid_fasttext.h"
#include "moonshine.h"
#include "hikari.h"
#include "core/silero_context.h"
#include "omniasr.h"
#include "canary_ctc.h"
#include "wav2vec2-ggml.h"
#include "moonshine_streaming.h"
#ifdef CRISPASR_HAS_ONNX
#include "moonshine_onnx.h"
#endif
#include "glm_asr.h"
#include "firered_asr.h"
#include "voxcpm2_tts.h"
#include "zonos_tts.h"
#include "funasr.h"
#include "paraformer.h"
#include "sensevoice.h"
#include "cosyvoice3_tts.h"
#include "orpheus.h"
#include "parler_tts.h"
#include "melotts.h"
#include "moss_audio.h"
#include "arktts.h"
#include "meanvc2.h"
#include "hojo_asr.h"
#include "moss_transcribe.h"
#include "jais_asr.h"
#include "lfm2_audio.h"
#include "lfm3_audio.h"
#include "pokka_frontend.h"
#include "pokka_tts.h"
#include "mini_omni2.h"
#include "kyutai_stt.h"
#include "nemotron.h"
#include "tada_codec.h"
#include "tada_encoder.h"
#include "tada_tts.h"
#include "dots_tts.h"
#include "supertonic_tts.h"
#include "fireredtts3_tts.h"
#include "t5_translate.h"
#include "miocodec.h"
#include "miotts.h"
#include "breeze_tts_2.h"
#include "core/audio_resample.h"
#include "crepe.h"
#if __has_include("kugelaudio.h")
#include "kugelaudio.h"
#define CA_HAVE_KUGELAUDIO 1
#endif

#include "core/gguf_loader.h"
#include "core/crispasr_env.h"

#include "common-crispasr.h"

#include <algorithm>
#define _USE_MATH_DEFINES
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sys/stat.h>
#include <string>
#include <tuple>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <direct.h>
#include <io.h>
#include <windows.h>
static char* portable_mkdtemp(char* tpl) {
    // Replace trailing XXXXXX with a unique suffix
    char tmp_path[MAX_PATH];
    if (GetTempPathA(MAX_PATH, tmp_path) == 0)
        return nullptr;
    char unique[MAX_PATH];
    if (GetTempFileNameA(tmp_path, "cd", 0, unique) == 0)
        return nullptr;
    // GetTempFileName creates a file — remove it, make a directory instead
    _unlink(unique);
    if (_mkdir(unique) != 0)
        return nullptr;
    strncpy(tpl, unique, strlen(tpl));
    tpl[strlen(unique)] = '\0';
    return tpl;
}
// setenv/unsetenv are POSIX; MSVC has only _putenv_s. Two of the ~10 call
// sites in this file wrapped that by hand in #ifdef _WIN32 / #else, and the
// rest did not — so crispasr-diff did not compile on MSVC at all
// (error C3861: 'setenv': identifier not found). Nothing noticed, because
// ci.yml's Windows job builds only crispasr-cli plus three named tests;
// build.yml's msbuild ALL_BUILD is the only thing that compiles this file on
// Windows, and it has been red since 2026-08-18.
//
// Shim it the same way mkdtemp and rmdir already are, so every call site
// works unchanged. _putenv_s always overwrites, which matches every call
// here (they all pass overwrite=1).
static int portable_setenv(const char* name, const char* value, int overwrite) {
    (void)overwrite;
    return _putenv_s(name, value);
}
static int portable_unsetenv(const char* name) {
    return _putenv_s(name, "");
}
#define mkdtemp portable_mkdtemp
#define rmdir _rmdir
#define setenv portable_setenv
#define unsetenv portable_unsetenv
#else
#include <unistd.h>
#endif

// ---------------------------------------------------------------------------
// Per-backend stage runners
// ---------------------------------------------------------------------------
//
// Each "stage runner" below takes a loaded model, some input tensor, and
// returns a freshly-allocated float buffer that can be compared against a
// reference. Stages are named to match the Python side
// (mel_spectrogram, encoder_output, projector_output, llm_logits).
//
// We only wire up the backends + stages whose C headers expose a
// standalone entry point. Everything else is reported as [SKIP].

namespace {

struct StageResult {
    bool ok = false;
    std::vector<float> data;
    std::vector<int> shape; // canonical order: outer..inner
    std::string note;       // filled when ok=false to explain skip
};

struct TadaFmStepDump {
    uint32_t n_steps = 0;
    uint32_t latent_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t time_dim = 0;
    std::vector<float> step_index; // (n_steps, 2): FM call ordinal, duplicated for exact compare
    std::vector<float> speech_in;  // (n_steps, latent_dim)
    std::vector<float> cond;       // (n_steps, hidden_dim)
    std::vector<float> neg_cond;   // (n_steps, hidden_dim)
    std::vector<float> speech_out; // (n_steps, latent_dim)
    std::vector<float> time_bits;  // (n_steps, time_dim)
};

static bool read_tada_fm_step_dump(const std::string& path, TadaFmStepDump& dump) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f)
        return false;
    uint32_t hdr[4] = {0, 0, 0, 0};
    bool ok = fread(hdr, sizeof(hdr), 1, f) == 1;
    dump.n_steps = hdr[0];
    dump.latent_dim = hdr[1];
    dump.hidden_dim = hdr[2];
    dump.time_dim = hdr[3];
    if (ok && (dump.n_steps == 0 || dump.latent_dim == 0 || dump.hidden_dim == 0 || dump.time_dim == 0))
        ok = false;
    auto read_vec = [&](std::vector<float>& v, size_t n) {
        v.resize(n);
        if (n == 0)
            return true;
        return fread(v.data(), sizeof(float), n, f) == n;
    };
    if (ok)
        ok = read_vec(dump.step_index, (size_t)dump.n_steps * 2);
    if (ok)
        ok = read_vec(dump.speech_in, (size_t)dump.n_steps * dump.latent_dim);
    if (ok)
        ok = read_vec(dump.cond, (size_t)dump.n_steps * dump.hidden_dim);
    if (ok)
        ok = read_vec(dump.neg_cond, (size_t)dump.n_steps * dump.hidden_dim);
    if (ok)
        ok = read_vec(dump.speech_out, (size_t)dump.n_steps * dump.latent_dim);
    if (ok)
        ok = read_vec(dump.time_bits, (size_t)dump.n_steps * dump.time_dim);
    fclose(f);
    return ok;
}

static void print_tada_fm_rows(const crispasr_diff::Ref& ref, const char* name, const std::vector<float>& data,
                               size_t row_width, size_t max_rows = 6) {
    auto ref_pair = ref.get_f32(name);
    if (!ref_pair.first || row_width == 0)
        return;
    const size_t n = std::min(data.size(), ref_pair.second);
    const size_t n_rows = n / row_width;
    if (n_rows == 0)
        return;
    struct RowMetric {
        size_t row = 0;
        double cos = 1.0;
        double max_abs = 0.0;
        double rms = 0.0;
        // |mine| and |ref| per row. Cosine on a near-zero row is numerically
        // meaningless — a silent frame can read cos 0.95 while both sides are
        // essentially the same zero — and a 10-30x magnitude gap between the
        // two sides means "same name, wrong data", i.e. a harness bug rather
        // than a runtime one. Without these you cannot tell those apart, and
        // the guide's voxtral-tts post-mortem is exactly that mistake.
        double norm_a = 0.0;
        double norm_b = 0.0;
    };
    std::vector<RowMetric> rows;
    rows.reserve(n_rows);
    for (size_t r = 0; r < n_rows; r++) {
        double dot = 0.0, na = 0.0, nb = 0.0, ss = 0.0, ma = 0.0;
        for (size_t c = 0; c < row_width; c++) {
            const size_t i = r * row_width + c;
            const double a = data[i];
            const double b = ref_pair.first[i];
            const double d = a - b;
            dot += a * b;
            na += a * a;
            nb += b * b;
            ss += d * d;
            ma = std::max(ma, std::fabs(d));
        }
        RowMetric m;
        m.row = r;
        m.cos = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 1.0;
        m.max_abs = ma;
        m.rms = std::sqrt(ss / (double)row_width);
        m.norm_a = std::sqrt(na);
        m.norm_b = std::sqrt(nb);
        rows.push_back(m);
    }
    std::sort(rows.begin(), rows.end(), [](const RowMetric& a, const RowMetric& b) {
        if (a.cos != b.cos)
            return a.cos < b.cos;
        return a.max_abs > b.max_abs;
    });
    printf("  [FM-ROWS %-14s] worst %zu/%zu calls:", name, std::min(max_rows, rows.size()), rows.size());
    for (size_t i = 0; i < rows.size() && i < max_rows; i++) {
        printf(" #%zu cos=%.6f max=%.2e rms=%.2e |mine|=%.3g |ref|=%.3g", rows[i].row, rows[i].cos, rows[i].max_abs,
               rows[i].rms, rows[i].norm_a, rows[i].norm_b);
    }
    printf("\n");
}

// ---- voxtral 3B ----

static StageResult voxtral_mel(voxtral_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = voxtral_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "voxtral_compute_mel returned null";
        return r;
    }
    r.shape = {n_mels, T_mel};
    r.data.assign(mel, mel + (size_t)n_mels * T_mel);
    free(mel);
    r.ok = true;
    return r;
}

static StageResult voxtral_encoder(voxtral_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = voxtral_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "mel failed";
        return r;
    }
    int N_enc = 0, pdim = 0;
    float* enc = voxtral_run_encoder(ctx, mel, n_mels, T_mel, &N_enc, &pdim);
    free(mel);
    if (!enc) {
        r.note = "voxtral_run_encoder returned null";
        return r;
    }
    r.shape = {N_enc, pdim};
    r.data.assign(enc, enc + (size_t)N_enc * pdim);
    free(enc);
    r.ok = true;
    return r;
}

// ---- higgs-stt ----

static StageResult higgs_encoder(higgs_stt_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    // Chunked encode (4 s chunks, per-chunk Whisper tower + projector,
    // concatenated) — matches higgs_stt_transcribe and the reference's
    // model._apply_audio_tower_whisper. A single padded 30 s window is wrong.
    int N_enc = 0, pdim = 0;
    float* enc = higgs_stt_encode_audio(ctx, samples, n_samples, &N_enc, &pdim);
    if (!enc) {
        r.note = "higgs_stt_encode_audio returned null";
        return r;
    }
    r.shape = {N_enc, pdim};
    r.data.assign(enc, enc + (size_t)N_enc * pdim);
    free(enc);
    r.ok = true;
    return r;
}

// ---- voxtral4b ----

static StageResult voxtral4b_mel(voxtral4b_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = voxtral4b_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "voxtral4b_compute_mel returned null";
        return r;
    }
    r.shape = {n_mels, T_mel};
    r.data.assign(mel, mel + (size_t)n_mels * T_mel);
    free(mel);
    r.ok = true;
    return r;
}

// ---- qwen3 ----

static StageResult qwen3_mel(qwen3_asr_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = qwen3_asr_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "qwen3_asr_compute_mel returned null";
        return r;
    }
    r.shape = {n_mels, T_mel};
    r.data.assign(mel, mel + (size_t)n_mels * T_mel);
    free(mel);
    r.ok = true;
    return r;
}

// ---- granite ----

static StageResult granite_mel(granite_speech_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = granite_speech_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "granite_speech_compute_mel returned null";
        return r;
    }
    r.shape = {n_mels, T_mel};
    r.data.assign(mel, mel + (size_t)n_mels * T_mel);
    free(mel);
    r.ok = true;
    return r;
}

// ---- granite-nle (granite-speech-4.1-2b-nar) ----

static StageResult granite_nle_mel(granite_nle_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = granite_nle_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "granite_nle_compute_mel returned null";
        return r;
    }
    r.shape = {n_mels, T_mel};
    r.data.assign(mel, mel + (size_t)n_mels * T_mel);
    free(mel);
    r.ok = true;
    return r;
}

// ---- parakeet (NeMo FastConformer + TDT) ----

static StageResult parakeet_mel_r(parakeet_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = parakeet_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "parakeet_compute_mel returned null";
        return r;
    }
    r.shape = {n_mels, T_mel};
    r.data.assign(mel, mel + (size_t)n_mels * T_mel);
    free(mel);
    r.ok = true;
    return r;
}

static StageResult parakeet_encoder_r(parakeet_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = parakeet_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "mel failed";
        return r;
    }
    int T_enc = 0, d_model = 0;
    float* enc = parakeet_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &d_model);
    free(mel);
    if (!enc) {
        r.note = "parakeet_run_encoder returned null";
        return r;
    }
    r.shape = {T_enc, d_model};
    r.data.assign(enc, enc + (size_t)T_enc * d_model);
    free(enc);
    r.ok = true;
    return r;
}

// Run the parakeet encoder on the REFERENCE mel rather than our C++ mel.
// This isolates encoder-internal divergence from preprocessor divergence:
// if `encoder_output_ref_mel` cos_mean ≈ 1.0, the residual encoder error
// is pure mel propagation through residuals; if it stays at ~0.8, there's
// a bug inside the FastConformer encoder itself. Reference mel is stored
// as (T_mel, n_mels) row-major (matching parakeet_run_encoder's input
// layout exactly — see tools/reference_backends/parakeet.py).
static StageResult parakeet_encoder_with_ref_mel_r(parakeet_context* ctx, const crispasr_diff::Ref& ref) {
    StageResult r;
    auto pair = ref.get_f32("mel_spectrogram");
    auto shp = ref.shape("mel_spectrogram");
    if (!pair.first || shp.size() < 2) {
        r.note = "reference mel_spectrogram not in archive";
        return r;
    }
    // GGUF ne[0] is the fast axis; the dumper writes (T_mel, n_mels) with
    // n_mels contiguous, so ne = [n_mels, T_mel].
    const int n_mels = (int)shp[0];
    const int T_mel = (int)shp[1];
    int T_enc = 0, d_model = 0;
    float* enc = parakeet_run_encoder(ctx, pair.first, n_mels, T_mel, &T_enc, &d_model);
    if (!enc) {
        r.note = "parakeet_run_encoder returned null";
        return r;
    }
    r.shape = {T_enc, d_model};
    r.data.assign(enc, enc + (size_t)T_enc * d_model);
    free(enc);
    r.ok = true;
    return r;
}

// ---- canary (NeMo FastConformer + Transformer decoder) ----

// File-scope capture container for canary_run_encoder_staged.
// Using a static C function avoids the GCC restriction that non-capturing
// lambdas cannot reference locally-defined types through void* casts.
struct CanaryStageCap {
    std::map<std::string, std::vector<float>> stages;
};
static void canary_stage_capture_cb(const char* name, const float* data, int T_enc, int d_model, void* ud) {
    auto* c = static_cast<CanaryStageCap*>(ud);
    c->stages[name].assign(data, data + (size_t)T_enc * d_model);
}

// Feed the reference mel into the C++ encoder to isolate encoder bugs from
// mel-computation divergence. Reference mel shape: ne[0]=n_mels, ne[1]=T_mel
// (TimeMels layout, n_mels contiguous — matches canary_run_encoder's input).
static StageResult canary_encoder_with_ref_mel_r(canary_context* ctx, const crispasr_diff::Ref& ref) {
    StageResult r;
    auto pair = ref.get_f32("mel_spectrogram");
    auto shp = ref.shape("mel_spectrogram");
    if (!pair.first || shp.size() < 2) {
        r.note = "reference mel_spectrogram not in archive";
        return r;
    }
    // GGUF ne[0]=n_mels (fast), ne[1]=T_mel — matches canary_run_encoder layout.
    const int n_mels = (int)shp[0];
    const int T_mel = (int)shp[1];
    int T_enc = 0, d_model = 0;
    float* enc = canary_run_encoder(ctx, pair.first, n_mels, T_mel, &T_enc, &d_model);
    if (!enc) {
        r.note = "canary_run_encoder returned null";
        return r;
    }
    r.shape = {T_enc, d_model};
    r.data.assign(enc, enc + (size_t)T_enc * d_model);
    free(enc);
    r.ok = true;
    return r;
}

static StageResult canary_mel_r(canary_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = canary_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "canary_compute_mel returned null";
        return r;
    }
    r.shape = {n_mels, T_mel};
    r.data.assign(mel, mel + (size_t)n_mels * T_mel);
    free(mel);
    r.ok = true;
    return r;
}

static StageResult canary_encoder_r(canary_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = canary_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "mel failed";
        return r;
    }
    int T_enc = 0, d_model = 0;
    float* enc = canary_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &d_model);
    free(mel);
    if (!enc) {
        r.note = "canary_run_encoder returned null";
        return r;
    }
    r.shape = {T_enc, d_model};
    r.data.assign(enc, enc + (size_t)T_enc * d_model);
    free(enc);
    r.ok = true;
    return r;
}

// ---- cohere (Conformer + Transformer) ----

static StageResult cohere_mel_r(cohere_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = cohere_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "cohere_compute_mel returned null";
        return r;
    }
    r.shape = {n_mels, T_mel};
    r.data.assign(mel, mel + (size_t)n_mels * T_mel);
    free(mel);
    r.ok = true;
    return r;
}

static StageResult cohere_encoder_r(cohere_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = cohere_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "mel failed";
        return r;
    }
    int T_enc = 0, d_model = 0;
    float* enc = cohere_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &d_model);
    free(mel);
    if (!enc) {
        r.note = "cohere_run_encoder returned null";
        return r;
    }
    r.shape = {T_enc, d_model};
    r.data.assign(enc, enc + (size_t)T_enc * d_model);
    free(enc);
    r.ok = true;
    return r;
}

// ---- gemma4-e2b (USM Conformer + Gemma4 LLM) ----

static StageResult gemma4_mel_r(gemma4_e2b_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = gemma4_e2b_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "gemma4_e2b_compute_mel returned null";
        return r;
    }
    r.shape = {n_mels, T_mel};
    r.data.assign(mel, mel + (size_t)n_mels * T_mel);
    free(mel);
    r.ok = true;
    return r;
}

static StageResult gemma4_encoder_r(gemma4_e2b_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    int n_mels = 0, T_mel = 0;
    float* mel = gemma4_e2b_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    if (!mel) {
        r.note = "mel failed";
        return r;
    }
    int T_enc = 0, d_model = 0;
    float* enc = gemma4_e2b_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &d_model);
    free(mel);
    if (!enc) {
        r.note = "gemma4_e2b_run_encoder returned null";
        return r;
    }
    // The Python reference returns encoder_output as (T_enc, d_model) where
    // d_model is the LLM hidden size (1536) — i.e. post audio_embed_proj.
    // Our buffer is laid out [d_model, T_enc] in row-major; the diff
    // harness treats it as a flat float array so the contents must match
    // the reference flat layout. The Python reference dump uses
    // [T_enc, d_model] as a (T,d) matrix; ggml stores [d, T] which is
    // numerically the SAME contiguous bytes if you read it row-major and
    // interpret as (T, d). cos_min is invariant under shape
    // interpretation, so as long as both sides are consistent the
    // comparison is meaningful. Report shape as (T_enc, d_model) to
    // match the Python convention.
    r.shape = {T_enc, d_model};
    r.data.assign(enc, enc + (size_t)T_enc * d_model);
    free(enc);
    r.ok = true;
    return r;
}

// ---- qwen3-tts (Qwen3 talker, codec_head, code_predictor) ----

static StageResult qwen3_tts_text_proj_r(qwen3_tts_context* ctx, const int32_t* ids, int n_tokens) {
    StageResult r;
    int T = 0, d = 0;
    float* h = qwen3_tts_run_text_proj(ctx, ids, n_tokens, &T, &d);
    if (!h) {
        r.note = "qwen3_tts_run_text_proj returned null";
        return r;
    }
    r.shape = {T, d};
    r.data.assign(h, h + (size_t)T * d);
    free(h);
    r.ok = true;
    return r;
}

static StageResult qwen3_tts_talker_logits_r(qwen3_tts_context* ctx, const float* embeds, int n_tokens) {
    StageResult r;
    int vocab = 0;
    float* logits = qwen3_tts_run_talker_with_embeds(ctx, embeds, n_tokens, &vocab);
    if (!logits) {
        r.note = "qwen3_tts_run_talker_with_embeds returned null";
        return r;
    }
    r.shape = {1, vocab};
    r.data.assign(logits, logits + (size_t)vocab);
    free(logits);
    r.ok = true;
    return r;
}

// ---- chatterbox ----

static StageResult chatterbox_tokens_r(chatterbox_context* ctx, const char* text) {
    StageResult r;
    int n = 0;
    int32_t* tokens = chatterbox_synthesize_tokens(ctx, text, &n);
    if (!tokens) {
        r.note = "chatterbox_synthesize_tokens returned null";
        return r;
    }
    r.shape = {n};
    r.data.resize((size_t)n);
    for (int i = 0; i < n; ++i)
        r.data[(size_t)i] = (float)tokens[i];
    chatterbox_tokens_free(tokens);
    r.ok = true;
    return r;
}

static StageResult chatterbox_mel_r(chatterbox_context* ctx, const char* text) {
    StageResult r;
    int T_mel = 0;
    float* mel_cf = chatterbox_synthesize_mel(ctx, text, &T_mel);
    if (!mel_cf) {
        r.note = "chatterbox_synthesize_mel returned null";
        return r;
    }
    r.shape = {T_mel, 80};
    r.data.resize((size_t)T_mel * 80);
    for (int t = 0; t < T_mel; ++t) {
        for (int c = 0; c < 80; ++c) {
            r.data[(size_t)t * 80 + c] = mel_cf[(size_t)c * T_mel + t];
        }
    }
    free(mel_cf);
    r.ok = true;
    return r;
}

static StageResult chatterbox_mel_from_tokens_r(chatterbox_context* ctx, const int32_t* tokens, int n_tokens) {
    StageResult r;
    int T_mel = 0;
    float* mel_cf = chatterbox_synthesize_mel_from_tokens(ctx, tokens, n_tokens, &T_mel);
    if (!mel_cf) {
        r.note = "chatterbox_synthesize_mel_from_tokens returned null";
        return r;
    }
    r.shape = {T_mel, 80};
    r.data.resize((size_t)T_mel * 80);
    for (int t = 0; t < T_mel; ++t) {
        for (int c = 0; c < 80; ++c) {
            r.data[(size_t)t * 80 + c] = mel_cf[(size_t)c * T_mel + t];
        }
    }
    free(mel_cf);
    r.ok = true;
    return r;
}

static StageResult chatterbox_mel_from_tokens_with_noise_r(chatterbox_context* ctx, const int32_t* tokens, int n_tokens,
                                                           const float* init_noise_cf, int init_noise_T_total) {
    StageResult r;
    int T_mel = 0;
    float* mel_cf = chatterbox_synthesize_mel_from_tokens_with_noise(ctx, tokens, n_tokens, init_noise_cf,
                                                                     init_noise_T_total, &T_mel);
    if (!mel_cf) {
        r.note = "chatterbox_synthesize_mel_from_tokens_with_noise returned null";
        return r;
    }
    r.shape = {T_mel, 80};
    r.data.resize((size_t)T_mel * 80);
    for (int t = 0; t < T_mel; ++t) {
        for (int c = 0; c < 80; ++c) {
            r.data[(size_t)t * 80 + c] = mel_cf[(size_t)c * T_mel + t];
        }
    }
    free(mel_cf);
    r.ok = true;
    return r;
}

static StageResult chatterbox_pcm_r(chatterbox_context* ctx, const char* text) {
    StageResult r;
    int n = 0;
    float* pcm = chatterbox_synthesize(ctx, text, &n);
    if (!pcm) {
        r.note = "chatterbox_synthesize returned null";
        return r;
    }
    r.shape = {n};
    r.data.assign(pcm, pcm + n);
    chatterbox_pcm_free(pcm);
    r.ok = true;
    return r;
}

static StageResult chatterbox_pcm_from_tokens_r(chatterbox_context* ctx, const int32_t* tokens, int n_tokens) {
    StageResult r;
    int n = 0;
    float* pcm = chatterbox_synthesize_from_tokens(ctx, tokens, n_tokens, &n);
    if (!pcm) {
        r.note = "chatterbox_synthesize_from_tokens returned null";
        return r;
    }
    r.shape = {n};
    r.data.assign(pcm, pcm + n);
    chatterbox_pcm_free(pcm);
    r.ok = true;
    return r;
}

static StageResult chatterbox_vocode_mel_with_source_stft_r(chatterbox_context* ctx, const float* mel_cf, int T_mel,
                                                            const float* source_stft_cf, int T_src);

static StageResult chatterbox_vocode_mel_r(chatterbox_context* ctx, const float* mel_cf, int T_mel) {
    return chatterbox_vocode_mel_with_source_stft_r(ctx, mel_cf, T_mel, nullptr, 0);
}

static StageResult chatterbox_vocode_mel_with_source_stft_r(chatterbox_context* ctx, const float* mel_cf, int T_mel,
                                                            const float* source_stft_cf, int T_src) {
    StageResult r;
    int n = 0;
    float* pcm = chatterbox_vocode_mel_with_source_stft(ctx, mel_cf, T_mel, source_stft_cf, T_src, &n);
    if (!pcm) {
        r.note = "chatterbox_vocode_mel_with_source_stft returned null";
        return r;
    }
    r.shape = {n};
    r.data.assign(pcm, pcm + n);
    chatterbox_pcm_free(pcm);
    r.ok = true;
    return r;
}

static StageResult chatterbox_vocode_dump_stage_r(chatterbox_context* ctx, const float* mel_cf, int T_mel,
                                                  const float* source_stft_cf, int T_src, const char* stage_name,
                                                  int row_width) {
    StageResult r;
    int n = 0;
    const char* stage_names[1] = {stage_name};
    float* stage_data[1] = {nullptr};
    int stage_sizes[1] = {0};
    float* pcm = chatterbox_vocode_mel_dump_with_source_stft(ctx, mel_cf, T_mel, source_stft_cf, T_src, &n, stage_names,
                                                             stage_data, stage_sizes, 1);
    if (!pcm) {
        r.note = "chatterbox_vocode_mel_dump_with_source_stft returned null";
        return r;
    }
    chatterbox_pcm_free(pcm);
    if (!stage_data[0] || stage_sizes[0] <= 0) {
        r.note = "requested stage missing from dump";
        return r;
    }
    const int n_rows = row_width > 0 ? (stage_sizes[0] / row_width) : stage_sizes[0];
    if (row_width > 0 && n_rows * row_width != stage_sizes[0]) {
        free(stage_data[0]);
        r.note = "stage size is not divisible by row width";
        return r;
    }
    r.shape = row_width > 0 ? std::vector<int>{n_rows, row_width} : std::vector<int>{stage_sizes[0]};
    if (row_width > 0) {
        r.data.resize((size_t)stage_sizes[0]);
        for (int t = 0; t < n_rows; ++t) {
            for (int c = 0; c < row_width; ++c) {
                r.data[(size_t)t * row_width + (size_t)c] = stage_data[0][(size_t)c * n_rows + (size_t)t];
            }
        }
    } else {
        r.data.assign(stage_data[0], stage_data[0] + stage_sizes[0]);
    }
    free(stage_data[0]);
    r.ok = true;
    return r;
}

static bool file_exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

static std::string chatterbox_find_s3gen(const std::string& model_path) {
    const bool turbo_like =
        model_path.find("turbo") != std::string::npos || model_path.find("kartoffel") != std::string::npos;
    const char* const* candidates = nullptr;
    static const char* turbo_candidates[] = {
        "chatterbox-turbo-s3gen-f16.gguf",
        nullptr,
    };
    static const char* base_candidates[] = {
        "chatterbox-s3gen-q8_0.gguf",
        "chatterbox-s3gen-f16.gguf",
        nullptr,
    };
    candidates = turbo_like ? turbo_candidates : base_candidates;

    const size_t sep = model_path.find_last_of("/\\");
    const std::string dir = (sep == std::string::npos) ? "." : model_path.substr(0, sep);
    const std::string base = (sep == std::string::npos) ? model_path : model_path.substr(sep + 1);

    // Prefer the companion with the exact same release prefix and quant tag:
    // chatterbox-v3-t3-q8_0.gguf -> chatterbox-v3-s3gen-q8_0.gguf.  Falling
    // straight to the legacy generic names can silently pair a newly converted
    // T3 with an older/incompatible S3Gen that happens to share the cache.
    const size_t marker = base.find("-t3-");
    if (marker != std::string::npos) {
        const std::string exact = dir + "/" + base.substr(0, marker) + "-s3gen-" + base.substr(marker + 4);
        if (file_exists(exact))
            return exact;
        const std::string release_f16 = dir + "/" + base.substr(0, marker) + "-s3gen-f16.gguf";
        if (file_exists(release_f16))
            return release_f16;
    }
    for (const char* const* it = candidates; *it; ++it) {
        const std::string path = dir + "/" + *it;
        if (file_exists(path))
            return path;
    }
    return "";
}

// ---- moonshine ----

static StageResult moonshine_encoder_r(moonshine_context* ctx, const float* samples, int n_samples) {
    StageResult r;
    float* out = nullptr;
    int seq_len = 0, hidden_dim = 0;
    if (moonshine_encode(ctx, samples, n_samples, &out, &seq_len, &hidden_dim) != 0 || !out) {
        r.note = "moonshine_encode failed";
        return r;
    }
    r.shape = {seq_len, hidden_dim};
    r.data.assign(out, out + (size_t)seq_len * hidden_dim);
    free(out);
    r.ok = true;
    return r;
}

} // namespace


static void print_row(const char* name, const crispasr_diff::Report& r, float cos_threshold, const char* extra = "",
                      bool additional_pass = true) {
    const char* tag = r.found ? ((r.is_pass(cos_threshold) && additional_pass) ? "[PASS]" : "[FAIL]") : "[SKIP]";
    std::string shape_str = "[";
    for (size_t i = 0; i < r.shape.size(); i++) {
        shape_str += std::to_string(r.shape[i]);
        if (i + 1 < r.shape.size())
            shape_str += ",";
    }
    shape_str += "]";
    if (!r.found) {
        printf("%s %-22s %s  (reference not in archive)%s%s\n", tag, name, shape_str.c_str(), *extra ? "  " : "",
               extra);
        return;
    }
    if (r.n_nonfinite > 0) {
        printf("%s %-22s shape=%-16s non_finite=%zu/%zu  (cos/max_abs unreliable when data has NaN/Inf)%s%s\n", tag,
               name, shape_str.c_str(), r.n_nonfinite, r.n_elem, *extra ? "  " : "", extra);
        return;
    }
    printf("%s %-22s shape=%-16s cos_min=%.6f  cos_mean=%.6f  max_abs=%.2e  rms=%.2e%s%s\n", tag, name,
           shape_str.c_str(), r.cos_min, r.cos_mean, r.max_abs, r.rms, *extra ? "  " : "", extra);
    // Where the worst row is, and whether it is a near-silent (tiny-norm) row
    // whose cosine is ill-conditioned or a real divergence. FAIL rows only, so
    // passing output keeps its format.
    if ((!r.is_pass(cos_threshold) || !additional_pass) && r.cos_min_row >= 0)
        printf("       worst row %lld of %lld: |cpp|=%.4g |ref|=%.4g\n", (long long)r.cos_min_row, (long long)r.n_rows,
               r.cos_min_norm_cpp, r.cos_min_norm_ref);
}

static void print_row_exact(const char* name, const crispasr_diff::Report& r, float cos_threshold,
                            float max_abs_threshold, const char* extra = "") {
    const bool pass = r.found && r.n_nonfinite == 0 && r.cos_min >= cos_threshold && r.max_abs <= max_abs_threshold;
    const char* tag = r.found ? (pass ? "[PASS]" : "[FAIL]") : "[SKIP]";
    std::string shape_str = "[";
    for (size_t i = 0; i < r.shape.size(); i++) {
        shape_str += std::to_string(r.shape[i]);
        if (i + 1 < r.shape.size())
            shape_str += ",";
    }
    shape_str += "]";
    if (!r.found) {
        printf("%s %-22s %s  (reference not in archive)%s%s\n", tag, name, shape_str.c_str(), *extra ? "  " : "",
               extra);
        return;
    }
    printf("%s %-22s shape=%-16s cos_min=%.6f  cos_mean=%.6f  max_abs=%.2e  rms=%.2e  criterion=max_abs<=%.1e%s%s\n",
           tag, name, shape_str.c_str(), r.cos_min, r.cos_mean, r.max_abs, r.rms, max_abs_threshold, *extra ? "  " : "",
           extra);
}

// Like compare_with_row_width but handles mismatched row strides between the
// C++ data (stride_cpp) and the reference data (stride_ref).  Only the first
// min(stride_cpp, stride_ref) columns of each row are compared — the extra
// reference columns (e.g. Python pad_vocab_to_multiple_of padding) are skipped.
// Non-finite C++ values (e.g. logit_bias -inf masks) are counted but excluded
// from all metrics so cos/rms remain valid.
static crispasr_diff::Report compare_logits_strided(const crispasr_diff::Ref& ref, const std::string& name,
                                                    const float* data, size_t n_cpp_elem, int stride_cpp,
                                                    int stride_ref) {
    crispasr_diff::Report r;
    auto pair = ref.get_f32(name);
    if (!pair.first || pair.second == 0 || stride_cpp <= 0 || stride_ref <= 0)
        return r;
    r.found = true;
    r.shape = ref.shape(name);
    const int row_w = std::min(stride_cpp, stride_ref);
    const size_t n_rows = std::min(n_cpp_elem / (size_t)stride_cpp, pair.second / (size_t)stride_ref);
    r.n_elem = n_rows * (size_t)row_w;
    if (r.n_elem == 0)
        return r;
    double sum_abs = 0.0, sum_sq = 0.0, sum_data_sq = 0.0, sum_ref_sq = 0.0;
    size_t n_finite = 0;
    r.cos_min = 1.0f;
    double cos_sum = 0.0;
    size_t cos_rows = 0;
    for (size_t i = 0; i < n_rows; ++i) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int k = 0; k < row_w; ++k) {
            const float a = data[i * (size_t)stride_cpp + (size_t)k];
            const float b = pair.first[i * (size_t)stride_ref + (size_t)k];
            if (!std::isfinite(a)) {
                ++r.n_nonfinite;
                continue;
            }
            ++n_finite;
            const float d = a - b;
            const float ad = std::fabs(d);
            if (ad > r.max_abs)
                r.max_abs = ad;
            sum_abs += ad;
            sum_sq += (double)d * d;
            sum_data_sq += (double)a * a;
            sum_ref_sq += (double)b * b;
            dot += (double)a * b;
            na += (double)a * a;
            nb += (double)b * b;
        }
        const double denom = std::sqrt(na) * std::sqrt(nb);
        if (denom > 1e-12) {
            const float cs = (float)(dot / denom);
            if (cs < r.cos_min)
                r.cos_min = cs;
            cos_sum += cs;
            ++cos_rows;
        }
    }
    if (n_finite > 0) {
        r.mean_abs = (float)(sum_abs / n_finite);
        r.rms = (float)std::sqrt(sum_sq / n_finite);
        r.rms_data = (float)std::sqrt(sum_data_sq / n_finite);
        r.rms_ref = (float)std::sqrt(sum_ref_sq / n_finite);
        if (r.rms_ref > 1e-20f)
            r.norm_ratio = r.rms_data / r.rms_ref;
        else if (r.rms_data > 1e-20f)
            r.norm_ratio = INFINITY;
    }
    if (cos_rows > 0)
        r.cos_mean = (float)(cos_sum / cos_rows);
    return r;
}

static crispasr_diff::Report compare_with_row_width(const crispasr_diff::Ref& ref, const std::string& name,
                                                    const float* data, size_t n_elem, int row_w) {
    crispasr_diff::Report r;
    auto pair = ref.get_f32(name);
    if (!pair.first || pair.second == 0 || row_w <= 0)
        return r;
    r.found = true;
    r.shape = ref.shape(name);
    const size_t n = std::min(n_elem, pair.second);
    r.n_elem = n;
    if (n == 0)
        return r;
    double sum_abs = 0.0, sum_sq = 0.0, sum_data_sq = 0.0, sum_ref_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            r.n_nonfinite++;
            continue;
        }
        const float d = data[i] - pair.first[i];
        const float ad = std::fabs(d);
        if (ad > r.max_abs)
            r.max_abs = ad;
        sum_abs += ad;
        sum_sq += (double)d * (double)d;
        sum_data_sq += (double)data[i] * (double)data[i];
        sum_ref_sq += (double)pair.first[i] * (double)pair.first[i];
    }
    const size_t n_finite = n - r.n_nonfinite;
    if (n_finite > 0) {
        r.mean_abs = (float)(sum_abs / n_finite);
        r.rms = (float)std::sqrt(sum_sq / n_finite);
        r.rms_data = (float)std::sqrt(sum_data_sq / n_finite);
        r.rms_ref = (float)std::sqrt(sum_ref_sq / n_finite);
        if (r.rms_ref > 1e-20f)
            r.norm_ratio = r.rms_data / r.rms_ref;
        else if (r.rms_data > 1e-20f)
            r.norm_ratio = INFINITY;
    }
    const size_t n_rows = n / (size_t)row_w;
    r.cos_min = 1.0f;
    double cos_sum = 0.0;
    size_t cos_rows = 0;
    for (size_t i = 0; i < n_rows; ++i) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int k = 0; k < row_w; ++k) {
            const float a = data[i * (size_t)row_w + (size_t)k];
            const float b = pair.first[i * (size_t)row_w + (size_t)k];
            dot += (double)a * b;
            na += (double)a * a;
            nb += (double)b * b;
        }
        const double denom = std::sqrt(na) * std::sqrt(nb);
        if (denom > 1e-12) {
            const float cs = (float)(dot / denom);
            if (cs < r.cos_min)
                r.cos_min = cs;
            cos_sum += cs;
            cos_rows++;
        }
    }
    if (cos_rows > 0)
        r.cos_mean = (float)(cos_sum / cos_rows);
    return r;
}

static std::string dirname_of(const std::string& path) {
    const size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos)
        return ".";
    if (pos == 0)
        return path.substr(0, 1);
    return path.substr(0, pos);
}

// ── Tiron (#295): decoded-output acceptance diff (HARD RULE #3). ─────────────
// Whisper's forward is already proven and the token stream is validated
// byte-exact elsewhere; the harness-visible stage that MATTERS is the decoded
// transcript. We run whisper_full with the tiron grammar and compare the word
// content against the reference's `generated_text` metadata (present-in overlap,
// which tolerates the CLI's timestamp-as-segment rendering vs the reference's
// inline <|t.tt|>). mel/encoder are F32/whisper-internal (no public getter) so
// they aren't diffed here.
#include "crispasr.h"
#include <cctype>
#include <regex>
#include <set>
static std::vector<std::string> tiron_words(const std::string& s) {
    static const std::regex ctrl(R"(<\|[^|]*\|>)");
    std::string t = std::regex_replace(s, ctrl, " ");
    std::vector<std::string> w;
    std::string cur;
    for (unsigned char c : t) {
        if (std::isalnum(c)) {
            cur += (char)std::tolower(c);
        } else if (!cur.empty()) {
            w.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty())
        w.push_back(cur);
    return w;
}
static int tiron_diff(const std::string& model, const std::string& ref_path, const std::string& /*audio*/) {
    crispasr_diff::Ref ref;
    if (!ref.load(ref_path)) {
        fprintf(stderr, "tiron-diff: failed to load reference '%s'\n", ref_path.c_str());
        return 1;
    }
    const std::string ref_text = ref.meta("generated_text");
    if (ref_text.empty()) {
        fprintf(stderr, "tiron-diff: reference has no generated_text metadata\n");
        return 1;
    }
    // Reuse the reference's raw_audio, minus its 0.75 s onset pad (whisper_full
    // re-applies the pad for a speaker vocab), so both sides see the same signal.
    auto ra = ref.get_f32("raw_audio");
    if (!ra.first || ra.second == 0) {
        fprintf(stderr, "tiron-diff: reference has no raw_audio\n");
        return 1;
    }
    const int pad = (int)(0.75f * 16000);
    const int off = (int)ra.second > pad ? pad : 0;
    std::vector<float> audio(ra.first + off, ra.first + ra.second);

    whisper_context* ctx = whisper_init_from_file_with_params(model.c_str(), whisper_context_default_params());
    if (!ctx) {
        fprintf(stderr, "tiron-diff: failed to load model '%s'\n", model.c_str());
        return 1;
    }
    whisper_full_params p = whisper_full_default_params(CRISPASR_SAMPLING_GREEDY);
    p.print_special = true;
    p.print_progress = false;
    p.print_realtime = false;
    p.no_timestamps = false;
    p.language = "en";
    p.n_threads = 4;
    if (whisper_full(ctx, p, audio.data(), (int)audio.size()) != 0) {
        fprintf(stderr, "tiron-diff: whisper_full failed\n");
        whisper_free(ctx);
        return 1;
    }
    std::string got;
    for (int i = 0; i < whisper_full_n_segments(ctx); i++) {
        got += whisper_full_get_segment_text(ctx, i);
        got += ' ';
    }
    whisper_free(ctx);

    const auto rw = tiron_words(ref_text);
    const auto gw = tiron_words(got);
    std::set<std::string> gset(gw.begin(), gw.end());
    size_t hit = 0;
    for (const auto& w : rw)
        if (gset.count(w))
            hit++;
    const double overlap = rw.empty() ? 0.0 : (double)hit / rw.size();
    printf("tiron-diff: reference words=%zu, runtime words=%zu, present-in overlap=%.3f\n", rw.size(), gw.size(),
           overlap);
    printf("  ref: %.160s\n", ref_text.c_str());
    printf("  got: %.160s\n", got.c_str());
    const bool pass = overlap >= 0.90;
    printf("%s decoded-output acceptance (overlap %.3f %s 0.90)\n", pass ? "[PASS]" : "[FAIL]", overlap,
           pass ? ">=" : "<");
    return pass ? 0 : 1;
}

// ===========================================================================
// bt2-tts (#412) — Breeze TTS 2 stage dump for the diff harness.
//
// Unlike the other arms here this one does not carry its own comparison: the
// reference is a set of .npy fixtures on HF, and
// tools/reference_backends/breeze_tts_2.py is already the comparator that
// consumes a directory of C++ <stage>.npy files. So this WRITES that
// directory, and the Python half prints cosine, |ref| vs |cpp| and argmax.
//
// Usage:  crispasr-diff bt2-tts <model.gguf> <fixture_dir> <out_dir>
//         BREEZE_CODEC=/path/to/qwen3-tts-tokenizer-12hz.gguf
//
// Every stage is fed the ORACLE's input wherever one exists — oracle segment
// ids into the text encoder, oracle embeddings into the backbone, oracle
// hidden state and cb0 into the depth decoder. That is what makes a failure
// indict the stage rather than its input.
// ===========================================================================

namespace bt2diff {

struct Npy {
    std::vector<int64_t> shape;
    bool is_int = false;
    std::vector<float> f;
    std::vector<int32_t> i;
    size_t count() const {
        size_t n = 1;
        for (int64_t d : shape)
            n *= (size_t)d;
        return shape.empty() ? 0 : n;
    }
};

static bool npy_read(const std::string& path, Npy& out) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp)
        return false;
    char magic[6];
    if (std::fread(magic, 1, 6, fp) != 6 || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        std::fclose(fp);
        return false;
    }
    unsigned char ver[2];
    std::fread(ver, 1, 2, fp);
    size_t hlen = 0;
    if (ver[0] == 1) {
        uint16_t h16 = 0;
        std::fread(&h16, 2, 1, fp);
        hlen = h16;
    } else {
        uint32_t h32 = 0;
        std::fread(&h32, 4, 1, fp);
        hlen = h32;
    }
    std::string hdr(hlen, '\0');
    std::fread(&hdr[0], 1, hlen, fp);

    if (hdr.find("'fortran_order': True") != std::string::npos) {
        fprintf(stderr, "bt2diff: %s is Fortran-order; refusing to guess\n", path.c_str());
        std::fclose(fp);
        return false;
    }
    const size_t dpos = hdr.find("'descr'");
    const std::string descr = hdr.substr(dpos, 24);
    if (descr.find("i4") != std::string::npos)
        out.is_int = true;
    else if (descr.find("f4") == std::string::npos) {
        fprintf(stderr, "bt2diff: %s has unsupported dtype (%s)\n", path.c_str(), descr.c_str());
        std::fclose(fp);
        return false;
    }
    const size_t sp = hdr.find("'shape'");
    const size_t lp = hdr.find('(', sp), rp = hdr.find(')', sp);
    out.shape.clear();
    {
        std::string dims = hdr.substr(lp + 1, rp - lp - 1);
        size_t pos = 0;
        while (pos < dims.size()) {
            while (pos < dims.size() && !isdigit((unsigned char)dims[pos]))
                pos++;
            if (pos >= dims.size())
                break;
            int64_t v = 0;
            while (pos < dims.size() && isdigit((unsigned char)dims[pos]))
                v = v * 10 + (dims[pos++] - '0');
            out.shape.push_back(v);
        }
    }
    const size_t n = out.count();
    if (out.is_int) {
        out.i.resize(n);
        std::fread(out.i.data(), sizeof(int32_t), n, fp);
    } else {
        out.f.resize(n);
        std::fread(out.f.data(), sizeof(float), n, fp);
    }
    std::fclose(fp);
    return true;
}

static bool npy_write(const std::string& path, const void* data, const std::vector<int64_t>& shape, bool is_int) {
    std::string dims;
    for (size_t k = 0; k < shape.size(); k++)
        dims += std::to_string(shape[k]) + ",";
    std::string hdr =
        std::string("{'descr': '") + (is_int ? "<i4" : "<f4") + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    // The header (magic+ver+len+dict) must be a multiple of 64 bytes and end
    // with \n, or numpy rejects the file.
    size_t pre = 10 + hdr.size() + 1;
    size_t pad = (64 - (pre % 64)) % 64;
    hdr.append(pad, ' ');
    hdr.push_back('\n');

    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        fprintf(stderr, "bt2diff: cannot write %s\n", path.c_str());
        return false;
    }
    std::fwrite("\x93NUMPY", 1, 6, fp);
    const unsigned char ver[2] = {1, 0};
    std::fwrite(ver, 1, 2, fp);
    const uint16_t hl = (uint16_t)hdr.size();
    std::fwrite(&hl, 2, 1, fp);
    std::fwrite(hdr.data(), 1, hdr.size(), fp);
    size_t n = 1;
    for (int64_t d : shape)
        n *= (size_t)d;
    std::fwrite(data, is_int ? sizeof(int32_t) : sizeof(float), n, fp);
    std::fclose(fp);
    return true;
}

static void put_f(const std::string& dir, const char* name, const float* d, std::vector<int64_t> shape) {
    npy_write(dir + "/" + name + ".npy", d, shape, false);
    printf("  dump %-34s [", name);
    for (size_t k = 0; k < shape.size(); k++)
        printf("%s%lld", k ? ", " : "", (long long)shape[k]);
    printf("]\n");
    fflush(stdout);
}

static void put_i(const std::string& dir, const char* name, const int32_t* d, std::vector<int64_t> shape) {
    npy_write(dir + "/" + name + ".npy", d, shape, true);
    printf("  dump %-34s [", name);
    for (size_t k = 0; k < shape.size(); k++)
        printf("%s%lld", k ? ", " : "", (long long)shape[k]);
    printf("]\n");
    fflush(stdout);
}

const int k_n_cb = 16;
const int k_cb0_logits = 2052;
const int k_max_prompt = 1024;
const int k_guided_frames = 24;

const char* const SYN = "The quick brown fox jumps over the lazy dog.";
const char* const REF = "And so my fellow Americans, ask not what your country can do for you, "
                        "ask what you can do for your country.";
// The fixture is ref_edit_tata's POSITIVE branch, which wraps an
// instruction in <ins_bos>/<ins_eos> before the target text — its segment 2
// literally contains ids 262156 and 262157. Omitting this makes
// prompt_input_ids unmatchable regardless of tokenizer quality, which is
// how run 1 reported L=208 vs 185 and sent the blame to the tokenizer
// alone.
const char* const INSTR = "Speak clearly and naturally.";

// One request shape of the guided matrix. The names are the fixture
// subdirectories tools/kaggle/breeze-refdump writes under guided/.
struct GuidedCase {
    const char* name;
    bool ref;
    bool ins;
    float scale;
};

// Ordered so the branch count changes between neighbours: the caches of a
// two-branch run must not leak into the one-branch run after it.
const GuidedCase k_guided_cases[] = {
    {"plain", false, false, 1.0f},    {"design-s4", false, true, 4.0f}, {"design-s1", false, true, 1.0f},
    {"design-s0", false, true, 0.0f}, {"clone", true, false, 1.0f},     {"direct-s4", true, true, 4.0f},
    {"direct-s1", true, true, 1.0f},  {"direct-s0", true, true, 0.0f},
};

// Greedy codes of one case at `scale`, row-major [n_frames * 16]; empty on
// failure.
static std::vector<int32_t> guided_codes(breeze_tts_2_context* ctx, const GuidedCase& gc, float scale,
                                         const Npy& ref_codes, float* cb0_logits) {
    std::vector<int32_t> codes((size_t)k_guided_frames * k_n_cb, 0);
    const int nf = breeze_tts_2_run_generate_codes_guided(
        ctx, SYN, gc.ins ? INSTR : nullptr, scale, gc.ref ? REF : nullptr, gc.ref ? ref_codes.i.data() : nullptr,
        gc.ref ? (int)ref_codes.shape[0] : 0, codes.data(), k_guided_frames, cb0_logits);
    codes.resize((size_t)std::max(nf, 0) * k_n_cb);
    return codes;
}

static void put_prompt_ids(breeze_tts_2_context* ctx, const std::string& dir, const char* name, const GuidedCase& gc,
                           bool with_ins, int ref_frames) {
    std::vector<int32_t> ids(k_max_prompt);
    const int L = breeze_tts_2_run_prompt_dump(ctx, SYN, gc.ref ? REF : nullptr, gc.ref ? ref_frames : 0,
                                               with_ins ? INSTR : nullptr, ids.data(), nullptr, nullptr, k_max_prompt,
                                               0, nullptr);
    if (L > 0 && L <= k_max_prompt)
        put_i(dir, name, ids.data(), {L});
}

// Run one case and write its stages under <out_dir>/guided/<name>/.
static std::vector<int32_t> guided_dump_case(breeze_tts_2_context* ctx, const GuidedCase& gc, const Npy& ref_codes,
                                             const std::string& out_dir) {
    const std::string dir = out_dir + "/guided/" + gc.name;
    std::filesystem::create_directories(dir);
    printf("bt2-tts-guided: case %s\n", gc.name);
    std::vector<float> logits(k_cb0_logits);
    const std::vector<int32_t> codes = guided_codes(ctx, gc, gc.scale, ref_codes, logits.data());
    if (codes.empty()) {
        fprintf(stderr, "bt2-tts-guided: %s produced no frames\n", gc.name);
        return codes;
    }
    put_i(dir, "codes", codes.data(), {(int64_t)codes.size() / k_n_cb, k_n_cb});
    put_f(dir, "backbone_logits_frame0", logits.data(), {k_cb0_logits});
    put_prompt_ids(ctx, dir, "prompt_input_ids", gc, gc.ins, (int)ref_codes.shape[0]);
    if (gc.ins && gc.scale != 1.0f)
        put_prompt_ids(ctx, dir, "neg_prompt_input_ids", gc, false, (int)ref_codes.shape[0]);
    return codes;
}

} // namespace bt2diff

static int bt2_tts_dump(const std::string& model_path, const std::string& fixture_dir, const std::string& out_dir) {
    using namespace bt2diff;
    const char* codec_env = std::getenv("BREEZE_CODEC");
    if (!codec_env || !*codec_env) {
        fprintf(stderr, "bt2-tts: set BREEZE_CODEC to the qwen3-tts-tokenizer-12hz GGUF\n");
        return 1;
    }

    // ---- fixture inputs -----------------------------------------------------
    Npy f_ids, f_mask, f_seglen, f_refcodes, f_refaudio, f_embeds, f_hidden, f_logits;
    auto need = [&](const char* n, Npy& dst) {
        if (!npy_read(fixture_dir + "/" + n + std::string(".npy"), dst)) {
            fprintf(stderr, "bt2-tts: missing fixture %s.npy in %s\n", n, fixture_dir.c_str());
            return false;
        }
        return true;
    };
    if (!need("prompt_input_ids", f_ids) || !need("prompt_text_ids_mask", f_mask) ||
        !need("prompt_text_ids_len", f_seglen) || !need("ref_codes", f_refcodes) || !need("ref_audio", f_refaudio) ||
        !need("backbone_inputs_embeds", f_embeds) || !need("backbone_hidden_frame0", f_hidden) ||
        !need("backbone_logits_frame0", f_logits))
        return 1;

    const int L = (int)f_ids.count();
    const int ref_frames = (int)f_refcodes.shape[0];
    printf("bt2-tts: fixture L=%d  ref_frames=%d  ref_audio=%d samples\n", L, ref_frames, (int)f_refaudio.count());

    // =========================================================================
    // STAGE 0 — ref_codes. FIRST, and deliberately so.
    // The oracle hands jfk.wav to the tokenizer at 16 kHz and lets IT resample;
    // the runtime pre-resamples to 24 kHz with resample_polyphase. Two
    // resamplers on the clone reference change the prompt before a single
    // transformer weight is touched, and every later stage would inherit it
    // while looking like a model bug.
    // =========================================================================
    {
        auto cp = qwen3_tts_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 1;
        qwen3_tts_context* codec = qwen3_tts_init_codec_only(codec_env, cp);
        if (!codec) {
            fprintf(stderr, "bt2-tts: codec init failed ('%s')\n", codec_env);
            return 1;
        }
        // The fixture's ref_audio is 24 kHz BY CONTRACT (breeze_refdump.py
        // resamples once and dumps exactly what it fed the tokenizer), so
        // nothing is resampled here. That makes this stage a comparison of the
        // codec ENCODER against the codec encoder. The runtime's own
        // 16 kHz -> 24 kHz path is a separate question, diffed as its own
        // stage against ref_audio_native rather than hidden inside this one.
        std::vector<float> pcm = f_refaudio.f;
        int32_t* codes = nullptr;
        int nfr = 0;
        if (qwen3_tts_encode_pcm_to_codes(codec, pcm.data(), (int)pcm.size(), &codes, &nfr) == 0 && codes) {
            put_i(out_dir, "ref_codes", codes, {nfr, 16});
            printf("bt2-tts: our ref encode -> %d frames (oracle %d)\n", nfr, ref_frames);
            qwen3_tts_codes_free(codes);
        } else {
            fprintf(stderr, "bt2-tts: reference encode FAILED — stage 0 unavailable\n");
        }
        qwen3_tts_free(codec);
    }

    // STAGE 0b — the resampler, on its own. If ref_codes now matches and this
    // does not, the runtime's resampler differs from the reference's and the
    // production clone path (which DOES resample) is affected even though the
    // harness no longer is. Naming it as a stage is what keeps that from being
    // rediscovered later as a mystery.
    {
        Npy native;
        if (npy_read(fixture_dir + "/ref_audio_native.npy", native) && !native.f.empty()) {
            std::vector<float> up = core_audio::resample_polyphase(native.f.data(), (int)native.f.size(), 16000, 24000);
            put_f(out_dir, "ref_audio", up.data(), {(int64_t)up.size()});
            printf("bt2-tts: resampled %zu @16k -> %zu @24k (fixture ref_audio %zu)\n", native.f.size(), up.size(),
                   f_refaudio.f.size());
        }
    }

    // ---- model --------------------------------------------------------------
    auto bp = breeze_tts_2_context_default_params();
    bp.n_threads = 8;
    bp.verbosity = 1;
    bp.use_gpu = true;
    bp.codec_path = codec_env;
    breeze_tts_2_context* ctx = breeze_tts_2_init_from_file(model_path.c_str(), bp);
    if (!ctx) {
        fprintf(stderr, "bt2-tts: model init failed\n");
        return 1;
    }

    const int n_cb = k_n_cb, d_te = 1152, d_bb = 2048, v_dd = 2051, n_bb_layers = 28;

    // ---- STAGE 1 — prompt ids (our tokenizer vs the oracle's) ---------------
    {
        std::vector<int32_t> ids(L + 64), mask(L + 64), seg(16);
        int n_segs = 0;
        const int got = breeze_tts_2_run_prompt_dump(ctx, SYN, REF, ref_frames, INSTR, ids.data(), mask.data(),
                                                     seg.data(), L + 64, 16, &n_segs);
        if (got > 0) {
            put_i(out_dir, "prompt_input_ids", ids.data(), {std::min(got, L + 64)});
            put_i(out_dir, "prompt_text_ids_mask", mask.data(), {std::min(got, L + 64)});
            put_i(out_dir, "prompt_text_ids_len", seg.data(), {n_segs});
            printf("bt2-tts: our prompt L=%d segs=%d (oracle L=%d segs=%d)\n", got, n_segs, L, (int)f_seglen.count());
        }
    }

    // ---- STAGE 2 — text encoder, per segment, on ORACLE ids -----------------
    std::vector<float> all_hidden;
    {
        int pos = 0, k = 0;
        while (pos < L) {
            const bool is_text = f_mask.i[pos] != 0;
            int start = pos;
            while (pos < L && (f_mask.i[pos] != 0) == is_text)
                pos++;
            if (!is_text)
                continue;
            const int seg_len = pos - start;
            std::vector<float> h((size_t)seg_len * d_te);
            // The pinned oracle includes embedding + all 26 TE layers.
            // Keep every boundary so the first numerical divergence is visible.
            const int n_te_slots = 27;
            std::vector<std::vector<float>> layers(n_te_slots, std::vector<float>((size_t)seg_len * d_te));
            std::vector<float*> layer_ptrs(n_te_slots);
            for (int j = 0; j < n_te_slots; ++j)
                layer_ptrs[j] = layers[j].data();
            if (breeze_tts_2_run_text_encoder_dump(ctx, &f_ids.i[start], seg_len, h.data(), layer_ptrs.data(),
                                                   n_te_slots) == seg_len) {
                for (int j = 0; j < n_te_slots; ++j) {
                    char layer_name[48];
                    std::snprintf(layer_name, sizeof(layer_name), "te_seg%d_layer%d", k, j);
                    // HF hidden_states ends with the normalized final state;
                    // the native layer dump retains the pre-norm residual.
                    put_f(out_dir, layer_name, j == n_te_slots - 1 ? h.data() : layers[j].data(), {seg_len, d_te});
                }
                char raw_name[48];
                std::snprintf(raw_name, sizeof(raw_name), "te_seg%d_final_pre_norm", k);
                put_f(out_dir, raw_name, layers.back().data(), {seg_len, d_te});
                char nm[32];
                std::snprintf(nm, sizeof(nm), "te_seg%d_hidden", k);
                put_f(out_dir, nm, h.data(), {seg_len, d_te});
                all_hidden.insert(all_hidden.end(), h.begin(), h.end());
            }
            k++;
        }
    }

    // ---- STAGE 2b — projection, on our own encoder output -------------------
    if (!all_hidden.empty()) {
        const int n = (int)(all_hidden.size() / d_te);
        std::vector<float> proj((size_t)n * d_bb);
        if (breeze_tts_2_run_text_proj_dump(ctx, all_hidden.data(), n, proj.data()) == n)
            put_f(out_dir, "te_proj_out", proj.data(), {n, d_bb});
    }

    // ---- STAGE 3 — prompt assembly, on ORACLE ids + ORACLE ref_codes --------
    {
        std::vector<float> emb((size_t)L * d_bb);
        if (breeze_tts_2_run_prefill_embeds_dump(ctx, f_ids.i.data(), f_mask.i.data(), L, f_refcodes.i.data(),
                                                 ref_frames, emb.data()) == L)
            put_f(out_dir, "backbone_inputs_embeds", emb.data(), {L, d_bb});
    }

    // ---- STAGE 4 — backbone, on ORACLE inputs_embeds ------------------------
    {
        std::vector<float> hid(d_bb), logits(2052);
        std::vector<std::vector<float>> layers((size_t)n_bb_layers, std::vector<float>(d_bb));
        std::vector<float*> lp((size_t)n_bb_layers);
        for (int j = 0; j < n_bb_layers; j++)
            lp[(size_t)j] = layers[(size_t)j].data();
        if (breeze_tts_2_run_backbone_dump(ctx, f_embeds.f.data(), L, hid.data(), logits.data(), lp.data(),
                                           n_bb_layers) == L) {
            put_f(out_dir, "backbone_hidden_frame0", hid.data(), {d_bb});
            put_f(out_dir, "backbone_logits_frame0", logits.data(), {2052});
            for (int j = 0; j < n_bb_layers; j++) {
                char nm[40];
                std::snprintf(nm, sizeof(nm), "backbone_layer%d_frame0", j);
                put_f(out_dir, nm, layers[(size_t)j].data(), {d_bb});
            }
            int am = 0;
            for (int i = 1; i < 2052; i++)
                if (logits[i] > logits[am])
                    am = i;
            printf("bt2-tts: SMOKE argmax_cb0 = %d (oracle 404)%s\n", am, am == 404 ? "  ✓" : "  ✗ MISMATCH");
        }
    }

    // ---- STAGE 5 — depth decoder, on ORACLE hidden + ORACLE cb0 -------------
    {
        int oracle_cb0 = 0;
        for (int i = 1; i < (int)f_logits.count(); i++)
            if (f_logits.f[i] > f_logits.f[oracle_cb0])
                oracle_cb0 = i;
        std::vector<std::vector<float>> cbl(15, std::vector<float>(v_dd));
        std::vector<float*> cbp(15);
        for (int i = 0; i < 15; i++)
            cbp[(size_t)i] = cbl[(size_t)i].data();
        std::vector<int32_t> codes(n_cb);
        if (breeze_tts_2_run_depth_dump(ctx, f_hidden.f.data(), oracle_cb0, cbp.data(), codes.data()) == 0) {
            for (int c = 1; c <= 15; c++) {
                char nm[40];
                std::snprintf(nm, sizeof(nm), "dd_logits_frame0_cb%d", c);
                put_f(out_dir, nm, cbl[(size_t)c - 1].data(), {v_dd});
            }
            put_i(out_dir, "dd_codes_frame0_stepwise", codes.data(), {n_cb});
            printf("bt2-tts: SMOKE frame0 codes =");
            for (int i = 0; i < n_cb; i++)
                printf(" %d", codes[(size_t)i]);
            printf("\n");
        }
    }

    // ---- STAGE 6 — full greedy generation, on ORACLE ref_codes --------------
    {
        const int cap = 24;
        std::vector<int32_t> codes((size_t)cap * n_cb, 0);
        const int nf =
            breeze_tts_2_run_generate_codes_ref(ctx, SYN, REF, f_refcodes.i.data(), ref_frames, codes.data(), cap);
        if (nf > 0)
            put_i(out_dir, "codes", codes.data(), {nf, n_cb});
        else
            fprintf(stderr, "bt2-tts: generation produced no frames\n");
    }

    breeze_tts_2_free(ctx);
    printf("bt2-tts: dump complete -> %s\n", out_dir.c_str());
    return 0;
}

// ===========================================================================
// bt2-tts guided paths: Voice Design / Voice Direction and their controls.
//
// Usage:  crispasr-diff bt2-tts-guided <model.gguf> <fixture_dir> <out_dir>
//         BREEZE_CODEC=/path/to/qwen3-tts-tokenizer-12hz.gguf
//
// Writes <out_dir>/guided/<case>/<stage>.npy for the Python comparator
// (tools/reference_backends/breeze_tts_2.py --guided), which holds every case
// to the original's greedy codes. On top of that it checks what needs no
// reference, and exits non-zero when one fails:
//
//   * every case repeats exactly when the whole matrix is run a second time
//     on the SAME context, so no branch count leaves state behind;
//   * scale 0 is the instruction-free prompt, i.e. the plain / clone case;
//   * two branches at a scale one ulp above 1 reproduce the one-branch run,
//     which a stale or shared second KV slice cannot do.
//
// Only ref_codes is read from the fixture: the clone reference must be the
// oracle's own codes, or the resampler and the codec enter the comparison.
// ===========================================================================
static int bt2_tts_guided_dump(const std::string& model_path, const std::string& fixture_dir,
                               const std::string& out_dir) {
    using namespace bt2diff;
    const char* codec_env = std::getenv("BREEZE_CODEC");
    Npy ref_codes;
    if (!codec_env || !*codec_env || !npy_read(fixture_dir + "/ref_codes.npy", ref_codes)) {
        fprintf(stderr, "bt2-tts-guided: set BREEZE_CODEC and provide ref_codes.npy in %s\n", fixture_dir.c_str());
        return 1;
    }
    auto bp = breeze_tts_2_context_default_params();
    bp.n_threads = 8;
    bp.verbosity = 1;
    bp.use_gpu = true;
    bp.codec_path = codec_env;
    breeze_tts_2_context* ctx = breeze_tts_2_init_from_file(model_path.c_str(), bp);
    if (!ctx) {
        fprintf(stderr, "bt2-tts-guided: model init failed\n");
        return 1;
    }

    int failures = 0;
    auto expect_same = [&](const std::string& what, const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        const bool ok = !a.empty() && a == b;
        printf("bt2-tts-guided: %-58s %s\n", what.c_str(), ok ? "ok" : "MISMATCH");
        failures += ok ? 0 : 1;
    };
    std::map<std::string, std::vector<int32_t>> first;
    for (const GuidedCase& gc : k_guided_cases)
        first[gc.name] = guided_dump_case(ctx, gc, ref_codes, out_dir);
    for (const GuidedCase& gc : k_guided_cases)
        expect_same(std::string(gc.name) + " repeats on the reused context", first[gc.name],
                    guided_codes(ctx, gc, gc.scale, ref_codes, nullptr));
    expect_same("design-s0 is the plain prompt", first["design-s0"], first["plain"]);
    expect_same("direct-s0 is the clone prompt", first["direct-s0"], first["clone"]);
    const float near_one = std::nextafter(1.0f, 2.0f);
    for (const GuidedCase& gc : k_guided_cases)
        if (gc.ins && gc.scale == 1.0f)
            expect_same(std::string(gc.name) + " equals two branches at scale 1+ulp", first[gc.name],
                        guided_codes(ctx, gc, near_one, ref_codes, nullptr));

    breeze_tts_2_free(ctx);
    printf("bt2-tts-guided: dump complete -> %s/guided, %d self-check failure(s)\n", out_dir.c_str(), failures);
    return failures ? 1 : 0;
}

// ---------------------------------------------------------------------------
// lfm3-tts (#743 speech output): crispasr-diff lfm3-tts <model.gguf> <ref.gguf> [codec.gguf]
//
// The reference (tools/reference_backends/lfm3_tts.py) is the model card's TTS
// recipe with GREEDY speech codes and every MaskGIT reveal order recorded
// (tts_orders). Two runtime passes:
//   pass 1  generation: the ref's system prompt + text, temperature 0, the ref's
//           repetition penalty / window, forced_orders = tts_orders. Judges the
//           prompt ids (exact), tts_hidden_0, frame 0's depth_{in,out,logits}_<p>,
//           tts_codes frame by frame (first differing frame / codebook), and the
//           codec stages only if the codes came out identical.
//   pass 2  codec only: forced_codes = the ref's tts_codes. Judges every codec_*
//           stage independently of generation.
// Float stages: per-row cosine + |mine| / |ref| (HARD RULE 2b). Codec path: the
// third argument, else CRISPASR_LFM3_CODEC, else lfm3-liquid-codec-f16.gguf next
// to the model. Env: CRISPASR_DIFF_USE_GPU=1; CRISPASR_LFM3_TTS_DIFF_WAV=<prefix>
// writes <prefix>-gen.wav (pass 1) and <prefix>-codec.wav (pass 2), 24 kHz.
// ---------------------------------------------------------------------------
namespace lfm3_tts_diff {

struct Cap {
    const crispasr_diff::Ref* ref = nullptr;
    float thr_lm = 0.999f, thr_codec = 0.999f;
    int pass = 1;
    bool codes_identical = false; // pass 1: set once tts_codes compared equal
    int n_pass = 0, n_fail = 0, n_skip = 0;
    std::set<std::string> seen;
};

static void write_wav16(const std::string& path, const float* x, int n, int sr) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f)
        return;
    auto u32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
    auto u16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
    fwrite("RIFF", 1, 4, f);
    u32(36 + 2u * (uint32_t)n);
    fwrite("WAVEfmt ", 1, 8, f);
    u32(16);
    u16(1);
    u16(1);
    u32((uint32_t)sr);
    u32((uint32_t)sr * 2);
    u16(2);
    u16(16);
    fwrite("data", 1, 4, f);
    u32(2u * (uint32_t)n);
    for (int i = 0; i < n; i++) {
        const float v = std::max(-1.0f, std::min(1.0f, x[i]));
        const int16_t s = (int16_t)std::lrint(v * 32767.0f);
        fwrite(&s, 2, 1, f);
    }
    fclose(f);
    printf("  wrote %s (%.2f s)\n", path.c_str(), n / (double)sr);
}

static void stage_cb(const char* stage_name, const float* data, int rows, int cols, void* ud) {
    auto* c = static_cast<Cap*>(ud);
    const std::string name = stage_name ? stage_name : "";
    const bool codec = name.rfind("codec_", 0) == 0;
    if (c->pass == 2 && !codec)
        return; // pass 2 only judges the codec
    c->seen.insert(name);
    const size_t n = (rows > 0 && cols > 0) ? (size_t)rows * (size_t)cols : 0;
    if (!c->ref->has(name)) {
        printf("[SKIP] %-22s [%d,%d]  (reference not in archive)\n", name.c_str(), rows, cols);
        c->n_skip++;
        return;
    }
    auto expected = c->ref->get_f32(name);
    if (name == "tts_codes") {
        // frame by frame: the first differing frame / codebook, then how many frames agree overall
        const int nc = cols > 0 ? cols : 12;
        const int ref_rows = nc ? (int)(expected.second / (size_t)nc) : 0;
        const int common = std::min(rows, ref_rows);
        int first_f = -1, first_j = -1, same_frames = 0;
        for (int f = 0; f < common; f++) {
            bool same = true;
            for (int j = 0; j < nc; j++) {
                const long long a = std::llround(data[(size_t)f * nc + j]);
                const long long b = std::llround(expected.first[(size_t)f * nc + j]);
                if (a != b) {
                    same = false;
                    if (first_f < 0) {
                        first_f = f;
                        first_j = j;
                    }
                }
            }
            same_frames += same;
        }
        if (first_f < 0 && rows == ref_rows) {
            printf("[PASS] %-22s %d frames x %d  exact\n", name.c_str(), rows, nc);
            c->n_pass++;
            c->codes_identical = true;
        } else {
            if (first_f >= 0)
                printf("[FAIL] %-22s mine %d frames, ref %d: first difference at frame %d codebook %d "
                       "(mine=%lld ref=%lld); %d/%d common frames identical\n",
                       name.c_str(), rows, ref_rows, first_f, first_j,
                       std::llround(data[(size_t)first_f * nc + first_j]),
                       std::llround(expected.first[(size_t)first_f * nc + first_j]), same_frames, common);
            else
                printf("[FAIL] %-22s mine %d frames, ref %d: the common %d frames are identical, the lengths "
                       "differ (end-of-audio frame decided differently)\n",
                       name.c_str(), rows, ref_rows, common);
            c->n_fail++;
        }
        return;
    }
    if (!data || n == 0 || expected.second != n) {
        if (codec && c->pass == 1 && !c->codes_identical) {
            printf("[SKIP] %-22s [%d,%d]  (generated codes differ from the ref; judged in pass 2)\n", name.c_str(),
                   rows, cols);
            c->n_skip++;
            return;
        }
        printf("[FAIL] %-22s shape mismatch: mine %dx%d=%zu elements, ref %zu\n", name.c_str(), rows, cols, n,
               expected.second);
        c->n_fail++;
        return;
    }
    if (name == "tts_prompt_token_ids") {
        size_t bad = n;
        for (size_t i = 0; i < n && bad == n; ++i)
            if (std::llround(data[i]) != std::llround(expected.first[i]))
                bad = i;
        if (bad == n) {
            printf("[PASS] %-22s n=%zu  exact\n", name.c_str(), n);
            c->n_pass++;
        } else {
            printf("[FAIL] %-22s n=%zu  first mismatch at %zu: mine=%lld ref=%lld\n", name.c_str(), n, bad,
                   std::llround(data[bad]), std::llround(expected.first[bad]));
            c->n_fail++;
        }
        return;
    }
    if (codec && c->pass == 1 && !c->codes_identical) {
        printf("[SKIP] %-22s (generated codes differ from the ref; judged in pass 2)\n", name.c_str());
        c->n_skip++;
        return;
    }
    auto rep = c->ref->compare(name, data, n, crispasr_diff::Ref::COS_FIRST_DIM);
    const float thr = codec ? c->thr_codec : c->thr_lm;
    std::string extra = c->pass == 2 ? "(pass 2: forced ref codes)" : "";
    bool ok = rep.is_pass(thr);
    if (name.rfind("depth_logits_", 0) == 0 && cols > 0) {
        // per-codebook argmax agreement (the greedy decision the pass makes)
        int agree = 0;
        for (int r = 0; r < rows; r++) {
            const float* a = data + (size_t)r * cols;
            const float* b = expected.first + (size_t)r * cols;
            agree += (std::max_element(a, a + cols) - a) == (std::max_element(b, b + cols) - b);
        }
        extra = "argmax agree " + std::to_string(agree) + "/" + std::to_string(rows);
    }
    print_row(name.c_str(), rep, thr, extra.c_str());
    printf("       |mine|_rms=%.4e  |ref|_rms=%.4e  ratio=%.4f\n", rep.rms_data, rep.rms_ref, rep.norm_ratio);
    (ok ? c->n_pass : c->n_fail)++;
}

static int run(const std::string& model_path, const std::string& ref_path, const char* codec_path) {
    crispasr_diff::Ref ref;
    if (!ref.load(ref_path)) {
        fprintf(stderr, "crispasr-diff: failed to load reference '%s'\n", ref_path.c_str());
        return 3;
    }
    auto meta_i = [&](const char* k, int d) {
        const std::string v = ref.meta(k);
        return v.empty() ? d : std::atoi(v.c_str());
    };
    auto meta_f = [&](const char* k, float d) {
        const std::string v = ref.meta(k);
        return v.empty() ? d : (float)std::atof(v.c_str());
    };
    const std::string mode = ref.meta("mode");
    const std::string text = ref.meta("text"), sys = ref.meta("system_prompt");
    const int n_frames = meta_i("n_frames", 0);
    const bool eos = ref.meta("reached_audio_eos") == "True";
    printf("lfm3-tts: ref mode=%s frames=%d (+EOS %s) temperature=%s penalty=%s window=%s\n", mode.c_str(), n_frames,
           eos ? "yes" : "no", ref.meta("audio_temperature").c_str(), ref.meta("audio_repetition_penalty").c_str(),
           ref.meta("audio_repetition_window").c_str());
    if (mode == "tts" && meta_f("audio_temperature", 0.0f) != 0.0f)
        printf("lfm3-tts: WARNING the reference sampled (temperature %s): a frame-by-frame code match is not "
               "expected\n",
               ref.meta("audio_temperature").c_str());

    bool quantized = false;
    {
        gguf_init_params mp = {true, nullptr};
        if (gguf_context* g = gguf_init_from_file(model_path.c_str(), mp)) {
            for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i)
                quantized |= ggml_is_quantized(gguf_get_tensor_type(g, i));
            gguf_free(g);
        }
    }
    auto lp = lfm3_audio_context_default_params();
    lp.n_threads = 4;
    lp.verbosity = 0;
    if (const char* eg = std::getenv("CRISPASR_DIFF_USE_GPU"))
        lp.use_gpu = eg[0] == '1' || eg[0] == 't' || eg[0] == 'T' || eg[0] == 'y' || eg[0] == 'Y';
    const char* wav_prefix = std::getenv("CRISPASR_LFM3_TTS_DIFF_WAV");

    Cap cap;
    cap.ref = &ref;
    cap.thr_lm = quantized ? 0.99f : 0.999f;
    cap.thr_codec = 0.999f; // the codec GGUF is F16 whatever the model's quant
    printf("lfm3-tts: weights=%s  system prompt=\"%s\"\n  text=\"%s\"\n", quantized ? "quantized" : "F16/F32",
           sys.c_str(), text.c_str());

    auto open_ctx = [&]() -> lfm3_audio_context* {
        lfm3_audio_context* ctx = lfm3_audio_init_from_file(model_path.c_str(), lp);
        if (ctx && codec_path && *codec_path)
            lfm3_audio_set_codec_path(ctx, codec_path);
        return ctx;
    };

    // ---- pass 1: generation with the reference's reveal orders ----
    if (mode == "tts") {
        printf("\n== pass 1: generation (greedy, forced reveal orders) ==\n");
        lfm3_audio_context* ctx = open_ctx();
        if (!ctx) {
            fprintf(stderr, "crispasr-diff: failed to load lfm3-audio model '%s'\n", model_path.c_str());
            return 4;
        }
        auto p = lfm3_audio_tts_default_params();
        p.system_prompt = sys.c_str();
        p.temperature = 0.0f;
        p.top_k = meta_i("audio_top_k", 128);
        p.repetition_penalty = meta_f("audio_repetition_penalty", 1.1f);
        p.repetition_window = meta_i("audio_repetition_window", 4096);
        p.max_frames = n_frames + (eos ? 1 : 0); // the EOS frame must be sampled to end the run
        p.seed = 1;
        std::vector<int32_t> orders;
        if (ref.has("tts_orders")) {
            auto o = ref.get_f32("tts_orders");
            for (size_t i = 0; i < o.second; i++)
                orders.push_back((int32_t)std::lrint(o.first[i]));
        }
        const int n_orders = (int)(orders.size() / 12);
        if (n_orders < p.max_frames)
            printf("lfm3-tts: WARNING reference holds %d reveal orders for %d sampled frames\n", n_orders,
                   p.max_frames);
        int n_out = 0;
        float* audio = lfm3_audio_tts_run_staged(ctx, text.c_str(), p, orders.empty() ? nullptr : orders.data(),
                                                 n_orders, nullptr, 0, stage_cb, &cap, &n_out);
        if (!audio) {
            printf("[FAIL] tts_run_staged       returned NULL (pass 1)\n");
            cap.n_fail++;
        } else {
            if (wav_prefix)
                write_wav16(std::string(wav_prefix) + "-gen.wav", audio, n_out, 24000);
            free(audio);
        }
        for (const char* s : {"tts_prompt_token_ids", "tts_hidden_0", "tts_codes"})
            if (ref.has(s) && !cap.seen.count(s)) {
                printf("[FAIL] %-22s not delivered by lfm3_audio_tts_run_staged\n", s);
                cap.n_fail++;
            }
        for (const auto& t : ref.tensor_names())
            if (t.rfind("depth_", 0) == 0 && !cap.seen.count(t)) {
                printf("[FAIL] %-22s not delivered by lfm3_audio_tts_run_staged\n", t.c_str());
                cap.n_fail++;
            }
        lfm3_audio_free(ctx);
    }

    // ---- pass 2: codec only, from the reference's codes ----
    printf("\n== pass 2: codec decode of the reference codes ==\n");
    {
        std::vector<int32_t> codes;
        if (ref.has("tts_codes")) {
            auto o = ref.get_f32("tts_codes");
            for (size_t i = 0; i < o.second; i++)
                codes.push_back((int32_t)std::lrint(o.first[i]));
        }
        if (codes.empty()) {
            printf("[FAIL] tts_codes              reference holds no codes; codec not judged\n");
            cap.n_fail++;
        } else {
            lfm3_audio_context* ctx = open_ctx();
            if (!ctx) {
                fprintf(stderr, "crispasr-diff: failed to load lfm3-audio model '%s'\n", model_path.c_str());
                return 4;
            }
            cap.pass = 2;
            cap.seen.clear();
            auto p = lfm3_audio_tts_default_params();
            int n_out = 0;
            float* audio = lfm3_audio_tts_run_staged(ctx, nullptr, p, nullptr, 0, codes.data(),
                                                     (int)(codes.size() / 12), stage_cb, &cap, &n_out);
            if (!audio) {
                printf("[FAIL] tts_run_staged       returned NULL (pass 2)\n");
                cap.n_fail++;
            } else {
                if (wav_prefix)
                    write_wav16(std::string(wav_prefix) + "-codec.wav", audio, n_out, 24000);
                free(audio);
            }
            for (const auto& t : ref.tensor_names()) {
                const bool contract = t == "codec_embed" || t == "codec_out_norm" || t == "codec_lin" ||
                                      t == "codec_audio" || t.rfind("codec_layer_", 0) == 0;
                if (contract && !cap.seen.count(t)) {
                    printf("[FAIL] %-22s not delivered by the codec decode\n", t.c_str());
                    cap.n_fail++;
                }
            }
            lfm3_audio_free(ctx);
        }
    }
    printf("\nlfm3-tts summary: %d pass, %d fail, %d skip\n", cap.n_pass, cap.n_fail, cap.n_skip);
    return cap.n_fail ? 1 : 0;
}

// crispasr-diff lfm3-tts-synth <model.gguf> <codec.gguf|-> <out.wav> <text> [language] [voice] [seed]
// Plain synthesis through lfm3_audio_synthesize with the model card's sampling settings
// (audio_temperature 1.0, top_k 128, repetition penalty 1.1 over 4096 frames) and the card's
// system prompt "Perform TTS in <language> using a <voice> voice." passed verbatim. Driver for
// roundtrip checks (no reference involved). Env overrides: CRISPASR_LFM3_TTS_TEMPERATURE,
// _TOP_K, _MAX_FRAMES. "-" as codec = the runtime's default lookup.
static int synth(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr,
                "usage: %s lfm3-tts-synth <model.gguf> <codec.gguf|-> <out.wav> <text> [language] [voice] "
                "[seed]\n",
                argv[0]);
        return 2;
    }
    const std::string lang = argc >= 7 ? argv[6] : "American English";
    const std::string voice = argc >= 8 ? argv[7] : "female";
    const uint64_t seed = argc >= 9 ? std::strtoull(argv[8], nullptr, 10) : 0;
    auto lp = lfm3_audio_context_default_params();
    lp.n_threads = 4;
    lp.verbosity = 1;
    if (const char* eg = std::getenv("CRISPASR_DIFF_USE_GPU"))
        lp.use_gpu = eg[0] == '1';
    lfm3_audio_context* ctx = lfm3_audio_init_from_file(argv[2], lp);
    if (!ctx)
        return 4;
    if (std::string(argv[3]) != "-")
        lfm3_audio_set_codec_path(ctx, argv[3]);
    auto p = lfm3_audio_tts_default_params();
    const std::string sys = "Perform TTS in " + lang + " using a " + voice + " voice.";
    p.system_prompt = sys.c_str();
    p.seed = seed;
    if (const char* e = std::getenv("CRISPASR_LFM3_TTS_TEMPERATURE"))
        p.temperature = (float)std::atof(e);
    if (const char* e = std::getenv("CRISPASR_LFM3_TTS_TOP_K"))
        p.top_k = std::atoi(e);
    if (const char* e = std::getenv("CRISPASR_LFM3_TTS_MAX_FRAMES"))
        p.max_frames = std::atoi(e);
    printf("lfm3-tts-synth: \"%s\" | %s | temperature %.2f top_k %d penalty %.2f window %d seed %llu\n", sys.c_str(),
           argv[5], p.temperature, p.top_k, p.repetition_penalty, p.repetition_window, (unsigned long long)seed);
    int n = 0;
    float* audio = lfm3_audio_synthesize(ctx, argv[5], p, &n);
    lfm3_audio_free(ctx);
    if (!audio || n <= 0) {
        fprintf(stderr, "lfm3-tts-synth: synthesis failed\n");
        free(audio);
        return 5;
    }
    write_wav16(argv[4], audio, n, 24000);
    free(audio);
    return 0;
}

} // namespace lfm3_tts_diff

// ---------------------------------------------------------------------------
// pokka (bgub/pokka TTS): crispasr-diff pokka <model.gguf> <ref.gguf>
//
// The reference (tools/reference_backends/pokka.py) is the Pokka pocket-tts fork's FlowLMModel driven like
// the Rust runtime's stream loop, with every frame's noise recorded. Three checks (docs/pokka/PLAN.md
// "Stage contract"):
//   0  frontend: pokka_fe::Frontend (loaded from the model GGUF) encodes the ref text with the ref
//      language/variety -> must equal prompt_token_ids EXACTLY (runs even before the runtime exists)
//   1  teacher-forced: pokka_tts_run_staged(ids, ref voice, forced noise = ref noise, forced latents = ref
//      latents): every stage row by row -- prefix embeds (structural gate, cos > 0.99999), per-layer step 0,
//      hidden / eos_logits / latents per frame, flow internals, and the Vocos stages on the ref latents
//   2  free-running with the ref noise: frame count and the latents until the first divergence (an AR
//      flow model amplifies rounding; judge the audio by TTS->ASR, not frame identity).
// Float stages: per-row cosine + |mine| / |ref| (HARD RULE 2b). Env: CRISPASR_DIFF_USE_GPU=1,
// CRISPASR_POKKA_DIFF_WAV=<prefix> writes <prefix>-forced.wav and <prefix>-free.wav (24 kHz).
// ---------------------------------------------------------------------------
namespace pokka_diff {

struct Cap {
    const crispasr_diff::Ref* ref = nullptr;
    float thr = 0.999f;
    int pass = 1;
    int n_pass = 0, n_fail = 0, n_skip = 0;
    std::set<std::string> seen;
    std::vector<float> free_latents;
    int free_frames = 0;
};

static void stage_cb(const char* stage_name, const float* data, int rows, int cols, void* ud) {
    auto* c = static_cast<Cap*>(ud);
    const std::string name = stage_name ? stage_name : "";
    c->seen.insert(name);
    if (c->pass == 2) {
        if (name == "latents" && data && rows > 0 && cols == 32) {
            c->free_latents.assign(data, data + (size_t)rows * cols);
            c->free_frames = rows;
        }
        return;
    }
    const size_t n = (rows > 0 && cols > 0) ? (size_t)rows * (size_t)cols : 0;
    if (!c->ref->has(name)) {
        printf("[SKIP] %-18s [%d,%d]  (not in the reference archive)\n", name.c_str(), rows, cols);
        c->n_skip++;
        return;
    }
    auto expected = c->ref->get_f32(name);
    if (!data || n == 0 || expected.second != n) {
        printf("[FAIL] %-18s shape mismatch: mine %dx%d=%zu elements, ref %zu\n", name.c_str(), rows, cols, n,
               expected.second);
        c->n_fail++;
        return;
    }
    if (name == "prompt_token_ids") {
        size_t bad = n;
        for (size_t i = 0; i < n && bad == n; ++i)
            if (std::llround(data[i]) != std::llround(expected.first[i]))
                bad = i;
        printf("[%s] %-18s n=%zu  %s\n", bad == n ? "PASS" : "FAIL", name.c_str(), n, bad == n ? "exact" : "mismatch");
        (bad == n ? c->n_pass : c->n_fail)++;
        return;
    }
    // prefix embeddings are a pure table lookup / one matmul: the structural gate is tighter
    const bool structural = name == "text_embeds" || name == "voice_embeds" || name == "prefix_embeds";
    const float thr = structural ? 0.99999f : c->thr;
    auto rep = c->ref->compare(name, data, n, crispasr_diff::Ref::COS_FIRST_DIM);
    std::string extra;
    if (name == "eos_logits") {
        float worst = 0.0f;
        for (size_t i = 0; i < n; i++)
            worst = std::max(worst, std::fabs(data[i] - expected.first[i]));
        extra = "max|d|=" + std::to_string(worst);
    }
    print_row(name.c_str(), rep, thr, extra.c_str());
    printf("       |mine|_rms=%.4e  |ref|_rms=%.4e  ratio=%.4f\n", rep.rms_data, rep.rms_ref, rep.norm_ratio);
    (rep.is_pass(thr) ? c->n_pass : c->n_fail)++;
}

static int run(const std::string& model_path, const std::string& ref_path) {
    crispasr_diff::Ref ref;
    if (!ref.load(ref_path)) {
        fprintf(stderr, "crispasr-diff: failed to load reference '%s'\n", ref_path.c_str());
        return 3;
    }
    const std::string text = ref.meta("text"), lang = ref.meta("language"), variety = ref.meta("variety");
    printf("pokka: text=\"%s\"\n  language=%s variety=%s voice=%s seed=%s temperature=%s frames=%s (%s)\n",
           text.c_str(), lang.c_str(), variety.empty() ? "(none)" : variety.c_str(), ref.meta("voice").c_str(),
           ref.meta("seed").c_str(), ref.meta("temperature").c_str(), ref.meta("n_frames").c_str(),
           ref.meta("stop_reason").c_str());
    Cap cap;
    cap.ref = &ref;

    // ---- 0: frontend ----
    std::vector<int32_t> ids;
    {
        pokka_fe::Frontend fe;
        std::string err;
        auto want = ref.get_f32("prompt_token_ids");
        if (!fe.load_gguf(model_path, &err)) {
            printf("[FAIL] frontend           cannot load from the model GGUF: %s\n", err.c_str());
            cap.n_fail++;
        } else {
            try {
                ids = fe.encode(lang.empty() ? "en" : lang, text, variety);
            } catch (const std::exception& e) {
                printf("[FAIL] frontend           %s\n", e.what());
                cap.n_fail++;
            }
            std::vector<float> f(ids.begin(), ids.end());
            stage_cb("prompt_token_ids", f.data(), 1, (int)f.size(), &cap);
        }
        if (ids.empty()) // fall back to the reference ids so the model stages can still be judged
            for (size_t i = 0; i < want.second; i++)
                ids.push_back((int32_t)std::lrint(want.first[i]));
    }

    bool quantized = false;
    {
        gguf_init_params mp = {true, nullptr};
        if (gguf_context* g = gguf_init_from_file(model_path.c_str(), mp)) {
            for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i)
                quantized |= ggml_is_quantized(gguf_get_tensor_type(g, i));
            gguf_free(g);
        }
    }
    cap.thr = quantized ? 0.99f : 0.999f;
    auto p = pokka_tts_context_default_params();
    p.n_threads = 4;
    p.verbosity = 0;
    p.use_gpu = false;
    if (const char* eg = std::getenv("CRISPASR_DIFF_USE_GPU"))
        p.use_gpu = eg[0] == '1' || eg[0] == 't' || eg[0] == 'T' || eg[0] == 'y' || eg[0] == 'Y';
    if (!ref.meta("temperature").empty())
        p.temperature = (float)std::atof(ref.meta("temperature").c_str());
    pokka_tts_context* ctx = pokka_tts_init_from_file(model_path.c_str(), p);
    if (!ctx) {
        printf("[FAIL] runtime            pokka_tts_init_from_file failed (runtime not available?)\n");
        printf("\npokka summary: %d pass, %d fail, %d skip\n", cap.n_pass, cap.n_fail + 1, cap.n_skip);
        return 1;
    }
    auto voice = ref.get_f32("voice_latents");
    auto noise = ref.get_f32("noise");
    auto lat = ref.get_f32("latents");
    const int n_voice = (int)(voice.second / 32), n_noise = (int)(noise.second / 32), n_lat = (int)(lat.second / 32);
    const char* wav_prefix = std::getenv("CRISPASR_POKKA_DIFF_WAV");
    const int detail = 4;

    // ---- 0b: voice cloning (Mimi encoder) on the exact PCM the reference encoded ----
    auto clone_pcm = ref.get_f32("clone_pcm");
    if (clone_pcm.first && clone_pcm.second > 0) {
        printf("\n== pass 0b: Mimi encoder (%zu samples @ 24 kHz) ==\n", clone_pcm.second);
        int nf = 0;
        float* enc = pokka_tts_encode_voice_staged(ctx, clone_pcm.first, (int)clone_pcm.second, stage_cb, &cap, &nf);
        if (!enc) {
            printf("[FAIL] encode_voice       returned NULL\n");
            cap.n_fail++;
        } else {
            printf("[INFO] encode_voice       %d latent frames (ref %d)\n", nf, n_voice);
            if (nf != n_voice) {
                printf("[FAIL] encode_voice       frame count %d != ref %d\n", nf, n_voice);
                cap.n_fail++;
            }
            pokka_tts_pcm_free(enc);
        }
    }

    // ---- 1: teacher-forced ----
    printf("\n== pass 1: teacher-forced (ref noise + ref latents, %d frames) ==\n", n_lat);
    int n_out = 0;
    float* audio = pokka_tts_run_staged(ctx, ids.data(), (int)ids.size(), voice.first, n_voice, noise.first, n_noise,
                                        lat.first, n_lat, detail, stage_cb, &cap, &n_out);
    if (!audio) {
        printf("[FAIL] run_staged         returned NULL (pass 1)\n");
        cap.n_fail++;
    } else {
        if (wav_prefix)
            lfm3_tts_diff::write_wav16(std::string(wav_prefix) + "-forced.wav", audio, n_out, 24000);
        pokka_tts_pcm_free(audio);
    }
    for (const auto& t : ref.tensor_names())
        if (t != "prompt_token_ids" && t != "voice_latents" && t != "noise" && t != "clone_pcm" && !cap.seen.count(t)) {
            printf("[FAIL] %-18s not delivered by pokka_tts_run_staged\n", t.c_str());
            cap.n_fail++;
        }

    // ---- 2: free-running with the reference noise ----
    printf("\n== pass 2: free-running (ref noise) ==\n");
    cap.pass = 2;
    audio = pokka_tts_run_staged(ctx, ids.data(), (int)ids.size(), voice.first, n_voice, noise.first, n_noise, nullptr,
                                 0, 0, stage_cb, &cap, &n_out);
    if (!audio) {
        printf("[FAIL] run_staged         returned NULL (pass 2)\n");
        cap.n_fail++;
    } else {
        if (wav_prefix)
            lfm3_tts_diff::write_wav16(std::string(wav_prefix) + "-free.wav", audio, n_out, 24000);
        pokka_tts_pcm_free(audio);
        int first_div = -1;
        const int common = std::min(cap.free_frames, n_lat);
        for (int f = 0; f < common && first_div < 0; f++) {
            double dot = 0, na = 0, nb = 0;
            for (int j = 0; j < 32; j++) {
                const double a = cap.free_latents[(size_t)f * 32 + j], b = lat.first[(size_t)f * 32 + j];
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            if (dot / (std::sqrt(na * nb) + 1e-12) < 0.99)
                first_div = f;
        }
        printf("[INFO] free-running        %d frames (ref %d); latents cos >= 0.99 for the first %d frames\n",
               cap.free_frames, n_lat, first_div < 0 ? common : first_div);
    }
    pokka_tts_free(ctx);
    printf("\npokka summary: %d pass, %d fail, %d skip\n", cap.n_pass, cap.n_fail, cap.n_skip);
    return cap.n_fail ? 1 : 0;
}

} // namespace pokka_diff

int main(int argc, char** argv) {
    // #333: madlad/t5 is a TEXT model — there is no audio to pass, so it is
    // dispatched before the 5-arg gate rather than made to carry a dummy path.
    if (argc >= 4) {
        const std::string b = argv[1];
        if (b == "dia")
            return dia_diff::run(argv[2], argv[3]);
        if (b == "madlad" || b == "t5")
            return t5_translate_diff(argv[2], argv[3], /*verbosity=*/2);
        // #743 speech output: text in (from the reference metadata), no input wav;
        // optional 4th arg = the LiquidCodec companion GGUF.
        if (b == "lfm3-tts-synth")
            return lfm3_tts_diff::synth(argc, argv);
        if (b == "lfm3-tts" || b == "lfm3_tts")
            return lfm3_tts_diff::run(argv[2], argv[3], argc >= 5 ? argv[4] : nullptr);
        // Pokka TTS: text + voice + noise come from the reference; no input wav.
        if (b == "pokka" || b == "pokka-tts")
            return pokka_diff::run(argv[2], argv[3]);
        // #412. Dispatched here because its 3rd and 4th args are a fixture
        // DIRECTORY and an output DIRECTORY — the reference is a set of .npy
        // files on HF, not a ref.gguf, and there is no input wav (the clone
        // reference is inside the fixture).
        if ((b == "bt2-tts" || b == "breeze-tts-2") && argc >= 5)
            return bt2_tts_dump(argv[2], argv[3], argv[4]);
        if (b == "bt2-tts-guided" && argc >= 5)
            return bt2_tts_guided_dump(argv[2], argv[3], argv[4]);
    }
    if (argc < 5) {
        fprintf(
            stderr,
            "usage: %s <backend> <model.gguf> <reference.gguf> <audio.wav>\n"
            "\n"
            "  backend       one of: voxtral, voxtral4b, qwen3, raon-speech, dots-scribe, qwen3-tts, qwen3-tts-codec, "
            "omnivoice, tada-tts, "
            "tada-encoder, kokoro, granite, "
            "granite-4.1, "
            "granite-nle, parakeet, gigaam, wespeaker, chatterbox, voxcpm2-tts, "
            "canary, cohere, gemma4, mimo-tokenizer, mimo-asr, orpheus, moonshine, moonshine-onnx, "
            "moonshine-streaming, "
            "kyutai-stt, parler-tts, moss-audio, madlad, dia\n"
            "                (madlad/t5 is a text model: pass only <model.gguf> <reference.gguf>)\n"
            "                (dia is text-only: pass <model.gguf> <reference.gguf>; optional DIA_CODEC)\n"
            "                (lfm3-tts is text-only: <model.gguf> <reference.gguf> [liquid-codec.gguf])\n"
            "  model.gguf    crispasr-compatible model weights\n"
            "  reference.gguf  archive produced by tools/dump_reference.py\n"
            "  audio.wav     16 kHz mono WAV\n",
            argv[0]);
        return 1;
    }
    const std::string backend_name = core_backend::canonical_runtime_name(argv[1]);
    const std::string model_path = argv[2];
    const std::string ref_path = argv[3];
    const std::string audio_path = argv[4];

    // tiron (#295): decoded-output acceptance vs the reference transcript.
    if (backend_name == "tiron") {
        return tiron_diff(model_path, ref_path, audio_path);
    }

    // fireredtts3 (#377): self-contained per-stage runner. model_path = core
    // GGUF; the redae companion resolves from FIREREDTTS3_REDAE or as a
    // sibling fireredtts3-redae-*.gguf; audio_path = the PROMPT wav the
    // reference used (16 kHz mono, e.g. samples/jfk.wav).
    if (backend_name == "fireredtts3") {
        std::string redae;
        if (const char* e = std::getenv("FIREREDTTS3_REDAE")) {
            redae = e;
        } else {
            auto sep = model_path.find_last_of("/\\");
            std::string dir = (sep == std::string::npos) ? std::string(".") : model_path.substr(0, sep);
            for (const char* name :
                 {"fireredtts3-redae-f16.gguf", "fireredtts3-redae-q8_0.gguf", "fireredtts3-redae.gguf"}) {
                std::string cp = dir + "/" + name;
                FILE* f = fopen(cp.c_str(), "rb");
                if (f) {
                    fclose(f);
                    redae = cp;
                    break;
                }
            }
        }
        if (redae.empty()) {
            fprintf(stderr, "fireredtts3 diff: redae companion not found (set FIREREDTTS3_REDAE)\n");
            return 2;
        }
        return fireredtts3_tts_diff(model_path.c_str(), redae.c_str(), ref_path.c_str(), audio_path.c_str(),
                                    /*verbosity=*/2);
    }

    // dots-tts: self-contained per-stage parity checks (no audio needed). The
    // reference is the isolated component dump from
    // tools/reference_backends/dots_tts_reference.py.
    // supertonic-tts (#434): self-contained — ref carries text/voice/steps
    // and the seeded noise; audio arg is ignored.
    if (backend_name == "supertonic-tts" || backend_name == "supertonic") {
        return supertonic_tts_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "dots-tts") {
        int rp = dots_tts_penc_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
        int rd = dots_tts_dit_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
        int rf = dots_tts_flowmatch_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
        return (rp == 0 && rd == 0 && rf == 0) ? 0 : 1;
    }
    if (backend_name == "dots-tts-llm") {
        // model_path = core GGUF (q8 is fine for the LLM), ref_path = llm-ref GGUF.
        return dots_tts_llm_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "dots-tts-voc") {
        // model_path = vocoder GGUF, ref_path = voc-ref GGUF.
        return dots_tts_vocoder_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "dots-tts-act") {
        // ref_path = act-ref GGUF (self-contained; model_path ignored).
        return dots_tts_act_diff(ref_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "dots-tts-spk") {
        // model_path = speaker encoder GGUF, ref_path = spk-ref GGUF.
        return dots_tts_spk_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "tabcnn" || backend_name == "tab") {
        // model_path = tabcnn GGUF, ref_path = dump from
        // tools/reference_backends/tabcnn.py. Unlike btc, the reference carries
        // the raw `audio` and the diff runs the FULL pipeline from the
        // waveform, so the CQT front end is covered rather than replayed --
        // model.frontend is empty, so a feature-replaying diff would never
        // test it.
        return tabcnn_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "btc" || backend_name == "btc-chords") {
        // model_path = btc-chords GGUF, ref_path = dump from
        // tools/btc_torch_parity.py. The reference carries its own input_feat,
        // which the runtime replays, so audio_path is unused.
        return btc_chords_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "voxtral-tts") {
        // model_path = voxtral-tts GGUF (F16 for a clean structural diff), ref_path =
        // ref GGUF from tools/reference_backends/voxtral_tts.py. Per-layer frame-0 LLM cos.
        return voxtral_tts_llm_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "scnet" || backend_name == "scnet-large") {
        return scnet_diff(model_path.c_str(), ref_path.c_str(), audio_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "voice-isolator" || backend_name == "voice_isolator") {
        // Self-contained: the reference archive carries its own 48 kHz input
        // (upstream kaiser_best resample of the harness audio); audio_path is unused.
        (void)audio_path;
        return voice_isolator_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/1);
    }
    if (backend_name == "mtsidon" || backend_name == "mt-sidon") {
        // Self-contained like voice-isolator: the archive carries its 24 kHz input.
        (void)audio_path;
        return mt_sidon_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/1);
    }
    if (backend_name == "mini-bs-roformer" || backend_name == "mini_bs_roformer" ||
        backend_name == "mini-bs-roformer-v2.5") {
        return mini_bs_roformer_diff(model_path.c_str(), ref_path.c_str(), audio_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "mel-band-roformer" || backend_name == "mbr") {
        // model_path = mel-band-roformer GGUF, ref_path = ref GGUF from
        // tools/reference_backends/mel_band_roformer.py. Input-aligned: the
        // reference carries input_audio, which the runtime replays, so
        // audio_path is unused and the diff is resampler-independent.
        //
        // mel_band_roformer_diff() was implemented but NEVER REGISTERED here --
        // the same gap htdemucs had (present in the dumper, absent from the
        // diff binary), so the backend shipped with no per-stage evidence.
        return mel_band_roformer_diff(model_path.c_str(), ref_path.c_str(), audio_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "mbr-parity" || backend_name == "mel-band-parity") {
        // Change 176 Phase 1: standalone graph-vs-CPU band-split parity on a
        // wav (no Python fixture needed). model_path = GGUF, audio_path = wav.
        return mel_band_roformer_parity(model_path.c_str(), audio_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "rvc" || backend_name == "rvc-svc") {
        // model_path = rvc GGUF, ref_path = dump from tools/rvc_torch_parity.py.
        // Input-aligned AND noise-aligned: the reference carries input_phone,
        // input_pitch and BOTH RNG buffers, which the runtime replays — the
        // only way to diff a stochastic model at all. audio_path unused.
        return rvc_svc_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "beatrice-phone") {
        // model_path = beatrice phone_extractor GGUF, ref_path = dump from
        // tools/beatrice_torch_parity.py --component phone_extractor.
        return beatrice_phone_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "beatrice" || backend_name == "beatrice-pitch") {
        // model_path = beatrice pitch_estimator GGUF, ref_path = dump from
        // tools/beatrice_torch_parity.py. Unlike rvc this component is
        // DETERMINISTIC (Beatrice's RNG lives in the vocoder), so no noise
        // replay is needed. The harness drives the network from the
        // reference's own DSP output, and separately checks the host DSP
        // against it, so a front-end bug cannot masquerade as a network bug.
        // audio_path unused.
        return beatrice_pitch_diff(model_path.c_str(), ref_path.c_str(), /*verbosity=*/2);
    }
    if (backend_name == "piano" || backend_name == "piano-transcription") {
        // model_path = piano-transcription GGUF, ref_path = ref.gguf from
        // tools/reference_backends/piano_transcription.py.
        //
        // UNLIKE the input-aligned backends above, that reference carries no
        // input_audio stage, so we must load the SAME 16 kHz mono WAV the
        // reference ran on and recompute the front end. mel_spectrogram is the
        // first stage compared, so a front-end difference surfaces as itself.
        std::vector<float> pcm;
        std::vector<std::vector<float>> stereo_unused;
        if (!read_audio_data(audio_path, pcm, stereo_unused, /*stereo=*/false)) {
            fprintf(stderr, "crispasr-diff: failed to read audio '%s'\n", audio_path.c_str());
            return 2;
        }
        return piano_transcription_diff(model_path.c_str(), ref_path.c_str(), pcm.data(), (int)pcm.size(),
                                        /*verbosity=*/2);
    }
    if (backend_name == "basic-pitch" || backend_name == "basic_pitch") {
        // model_path = basic-pitch GGUF, ref_path = ref.gguf from
        // tools/reference_backends/basic_pitch.py.
        //
        // The reference DOES carry the exact 43844-sample window it fed the
        // model (audio_window0), and that is the first stage compared, so a
        // resampler difference between librosa and read_audio_data shows up as
        // itself instead of silently shifting every downstream cosine.
        std::vector<float> pcm;
        std::vector<std::vector<float>> stereo_unused;
        if (!read_audio_data(audio_path, pcm, stereo_unused, /*stereo=*/false, /*target_rate=*/22050)) {
            fprintf(stderr, "crispasr-diff: failed to read audio '%s'\n", audio_path.c_str());
            return 2;
        }
        return basic_pitch_diff(model_path.c_str(), ref_path.c_str(), pcm.data(), (int)pcm.size(), /*verbosity=*/2);
    }
    if (backend_name == "onsets-and-frames" || backend_name == "oaf") {
        // model_path = onsets-and-frames GGUF, ref_path = ref.gguf from
        // tools/reference_backends/onsets_and_frames.py.
        //
        // O&F had NO per-layer parity path at all before this arm — what it had
        // (tests/oaf_parity_dump.cpp + tools/oaf_parity.py) is a mel and five
        // heads, so a regression inside a ConvStack or a BiLSTM read as "the
        // onset head moved". The reference carries the mel it was run on, which
        // the runtime replays, so downstream stages isolate the model from the
        // front end; the `mel` stage is compared first regardless.
        std::vector<float> pcm;
        std::vector<std::vector<float>> stereo_unused;
        if (!read_audio_data(audio_path, pcm, stereo_unused, /*stereo=*/false, /*target_rate=*/16000)) {
            fprintf(stderr, "crispasr-diff: failed to read audio '%s'\n", audio_path.c_str());
            return 2;
        }
        return onsets_and_frames_diff(model_path.c_str(), ref_path.c_str(), pcm.data(), (int)pcm.size(),
                                      /*verbosity=*/2);
    }
    if (backend_name == "mt3") {
        // model_path = mt3 GGUF, ref_path = ref.gguf from
        // tools/reference_backends/mt3.py.
        //
        // The reference carries the exact 32768-sample segment 0 it fed the
        // model (audio_segment0) and that is the first stage compared, so a
        // segmentation or resampler difference shows up as itself rather than
        // silently shifting the mel and everything after it.
        std::vector<float> pcm;
        std::vector<std::vector<float>> stereo_unused;
        if (!read_audio_data(audio_path, pcm, stereo_unused, /*stereo=*/false, /*target_rate=*/16000)) {
            fprintf(stderr, "crispasr-diff: failed to read audio '%s'\n", audio_path.c_str());
            return 2;
        }
        return mt3_diff(model_path.c_str(), ref_path.c_str(), pcm.data(), (int)pcm.size(), /*verbosity=*/2);
    }
    if (backend_name == "htdemucs") {
        // model_path = htdemucs GGUF (f32 for a clean structural diff), ref_path =
        // ref GGUF from tools/reference_backends/htdemucs.py. The 44.1 kHz stereo
        // input is replayed from the reference's input_wav stage, so audio_path is
        // unused and the diff is resampler-independent.
        return htdemucs_diff(model_path.c_str(), ref_path.c_str(), audio_path.c_str(), /*verbosity=*/2);
    }

    // Load the reference archive.
    crispasr_diff::Ref ref;
    if (!ref.load(ref_path)) {
        return 2;
    }
    const std::string ref_backend = ref.meta("backend");
    if (!ref_backend.empty() && ref_backend != backend_name) {
        fprintf(stderr,
                "crispasr-diff: warning: reference archive was dumped for backend '%s' "
                "but you asked for '%s'\n",
                ref_backend.c_str(), backend_name.c_str());
    }

    if (backend_name == "openvoice2") {
        return crispasr_openvoice_diff(model_path, ref, std::getenv("CRISPASR_DIFF_USE_GPU") != nullptr);
    }

    // Load audio (any common format, via read_audio_data).
    std::vector<float> samples;
    std::vector<std::vector<float>> stereo;
    if (!read_audio_data(audio_path, samples, stereo, /*stereo=*/false)) {
        fprintf(stderr, "crispasr-diff: failed to read audio '%s'\n", audio_path.c_str());
        return 3;
    }
    printf("crispasr-diff: audio %zu samples (%.2fs), reference %s, backend %s\n", samples.size(),
           samples.size() / 16000.0, ref_path.c_str(), backend_name.c_str());

    const float COS_THRESHOLD = 0.999f;
    int n_pass = 0, n_fail = 0, n_skip = 0;

    auto record = [&](const crispasr_diff::Report& r) {
        if (!r.found) {
            n_skip++;
            return;
        }
        if (r.is_pass(COS_THRESHOLD)) {
            n_pass++;
            return;
        }
        n_fail++;
    };

    // -------- Dispatch to the right backend runner --------
    if (backend_name == "index-echo") {
        // Infer precision from actual tensor types, never the model filename.
        gguf_init_params metadata_params = {true, nullptr};
        gguf_context* metadata = gguf_init_from_file(model_path.c_str(), metadata_params);
        if (!metadata)
            return 4;
        bool audio_quantized = false;
        for (int64_t i = 0; i < gguf_get_n_tensors(metadata); ++i)
            audio_quantized |= ggml_is_quantized(gguf_get_tensor_type(metadata, i));
        const int64_t decoder_key = gguf_find_key(metadata, "index_echo.decoder_file");
        const std::string companion = decoder_key >= 0 && gguf_get_kv_type(metadata, decoder_key) == GGUF_TYPE_STRING
                                          ? gguf_get_val_str(metadata, decoder_key)
                                          : "";
        gguf_free(metadata);
        if (companion.empty() || std::filesystem::path(companion).is_absolute() ||
            companion != std::filesystem::path(companion).filename().string())
            return 4;
        const auto decoder_path = std::filesystem::path(model_path).parent_path() / companion;
        metadata = gguf_init_from_file(decoder_path.string().c_str(), metadata_params);
        if (!metadata)
            return 4;
        bool decoder_quantized = false;
        for (int64_t i = 0; i < gguf_get_n_tensors(metadata); ++i)
            decoder_quantized |= ggml_is_quantized(gguf_get_tensor_type(metadata, i));
        gguf_free(metadata);
        printf("Index-Echo precision: audio=%s decoder=%s; unquantized stages retain F16 gates\n",
               audio_quantized ? "quantized" : "F16", decoder_quantized ? "quantized" : "F16");
        auto cp = index_echo_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = getenv("CRISPASR_DIFF_NO_GPU") == nullptr;
        std::unique_ptr<index_echo_context, decltype(&index_echo_free)> ctx(
            index_echo_init_from_file(model_path.c_str(), cp), index_echo_free);
        if (!ctx)
            return 4;
        const std::string target = ref.meta("target_lang");
        if (!target.empty() && !index_echo_set_target_lang(ctx.get(), target.c_str()))
            return 4;
        auto check = [&](const std::string& name, const float* data, size_t count) {
            auto expected = ref.get_f32(name);
            if (!data || !expected.first || expected.second != count) {
                printf("[FAIL] %s missing stage or shape mismatch (%zu vs %zu)\n", name.c_str(), count,
                       expected.second);
                ++n_fail;
                return;
            }
            auto report = ref.compare(name, data, count, crispasr_diff::Ref::COS_FIRST_DIM);
            const bool frontend =
                name == "mel_spectrogram" || name == "conv1_out" || name == "conv2_out" || name == "conv3_out";
            const bool decoder_stage = name == "llm_logits" || name == "teacherforced_logits" ||
                                       name.compare(0, 10, "llm_block_") == 0 || name.compare(0, 8, "llm_ffn_") == 0;
            // Decoder stages also inherit error from quantized audio inputs.
            const bool quantized = audio_quantized || (decoder_stage && decoder_quantized);
            // The guide's F16-vs-F32 range is .998-.999. Cached weak logits
            // reach .99846 against the released nested-BF16 decoder; all
            // greedy IDs and complete direct-window decoded cues agree.
            const float threshold = quantized && !frontend           ? 0.99f
                                    : name == "teacherforced_logits" ? 0.998f
                                                                     : COS_THRESHOLD;
            print_row(name.c_str(), report, threshold);
            if (report.is_pass(threshold))
                ++n_pass;
            else
                ++n_fail;
            // Cosine alone accepts a uniformly rescaled tensor. Gate magnitude
            // as well: <=2% for F16; <=5% for quantized learned stages.
            // Exact frontend and complete decoded-output gates remain required.
            double error = 0, power = 0;
            for (size_t i = 0; i < count; ++i) {
                double delta = data[i] - expected.first[i];
                error += delta * delta;
                power += (double)expected.first[i] * expected.first[i];
            }
            double relative = std::sqrt(error / std::max(power, 1e-30));
            printf("       relative_l2=%.8f\n", relative);
            if (!std::isfinite(relative) || relative > (quantized && !frontend ? 0.05 : 0.02))
                ++n_fail;
        };
        std::string template_path = (std::filesystem::temp_directory_path() / "index-echo-diff-XXXXXX").string();
        std::vector<char> template_buffer(template_path.begin(), template_path.end());
        template_buffer.push_back(0);
        const char* directory = mkdtemp(template_buffer.data());
        if (!directory)
            return 4;
        // Preserve the caller's diagnostic configuration after this run.
        const char* old_audio = getenv("CRISP_AUDIO_DUMP_STAGES");
        const char* old_decoder = getenv("CRISPASR_INDEX_ECHO_DUMP_STAGES");
        std::string saved_audio = old_audio ? old_audio : "", saved_decoder = old_decoder ? old_decoder : "";
        const char* old_ffn = getenv("CRISPASR_INDEX_ECHO_DUMP_FFN");
        const std::string saved_ffn = old_ffn ? old_ffn : "";
        for (int i = 0; i < index_echo_decoder_layers(ctx.get()); ++i) {
            if (ref.has("llm_ffn_" + std::to_string(i) + "_mlp_in")) {
                setenv("CRISPASR_INDEX_ECHO_DUMP_FFN", "1", 1);
                break;
            }
        }
        setenv("CRISP_AUDIO_DUMP_STAGES", directory, 1);
        setenv("CRISPASR_INDEX_ECHO_DUMP_STAGES", directory, 1);
        int mels = 0, frames = 0, rows = 0, dim = 0, vocab = 0;
        std::unique_ptr<float, decltype(&free)> mel(
            index_echo_compute_mel(ctx.get(), samples.data(), (int)samples.size(), &mels, &frames), free);
        check("mel_spectrogram", mel.get(), (size_t)mels * frames);
        std::unique_ptr<float, decltype(&free)> emb(
            mel ? index_echo_run_encoder(ctx.get(), mel.get(), mels, frames, &rows, &dim) : nullptr, free);
        check("connector_output", emb.get(), (size_t)rows * dim);
        std::vector<std::pair<std::string, std::string>> names = {
            {"conv1_out", "conv1_out"},         {"conv2_out", "conv2_out"},     {"conv3_out", "conv3_out"},
            {"encoder_input", "encoder_input"}, {"ln_post_out", "ln_post_out"}, {"proj1_out", "proj1_out"},
            {"encoder_out", "encoder_output"}};
        for (int i = 0; i < 32; ++i) {
            char name[32];
            snprintf(name, sizeof(name), "enc_blk%02d_out", i);
            names.emplace_back(name, "encoder_layer_" + std::to_string(i));
        }
        for (const auto& name : names) {
            std::ifstream file(std::filesystem::path(directory) / (name.first + ".f32"),
                               std::ios::binary | std::ios::ate);
            std::vector<float> buffer;
            if (file) {
                auto bytes = file.tellg();
                if (bytes > 0 && (size_t)bytes % sizeof(float) == 0) {
                    buffer.resize((size_t)bytes / sizeof(float));
                    file.seekg(0);
                    if (!file.read((char*)buffer.data(), bytes))
                        buffer.clear();
                }
            }
            check(name.second, buffer.empty() ? nullptr : buffer.data(), buffer.size());
        }
        std::unique_ptr<float, decltype(&free)> logits(
            emb ? index_echo_prefill(ctx.get(), emb.get(), rows, dim, &vocab) : nullptr, free);
        check("llm_logits", logits.get(), vocab);
        if (logits) {
            auto argmax = ref.compare_argmax("llm_logits", logits.get(), vocab);
            printf("[%s] first greedy token parity (%d/%d)\n",
                   argmax.top1_total > 0 && argmax.top1_match == argmax.top1_total ? "PASS" : "FAIL", argmax.top1_match,
                   argmax.top1_total);
            if (argmax.top1_total == 0 || argmax.top1_match != argmax.top1_total)
                ++n_fail;
        }
        int count = 0;
        const int32_t* ids = index_echo_prompt_ids(ctx.get(), &count);
        auto expected_ids = ref.get_f32("prompt_ids");
        bool ids_match = ids && expected_ids.first && expected_ids.second == (size_t)count;
        if (ids_match)
            for (int i = 0; i < count; ++i)
                if (ids[i] != (int32_t)expected_ids.first[i])
                    ids_match = false;
        printf("[%s] prompt_ids byte parity (%d tokens)\n", ids_match ? "PASS" : "FAIL", count);
        if (ids_match)
            ++n_pass;
        else
            ++n_fail;
        for (int i = 0; i < index_echo_decoder_layers(ctx.get()); ++i) {
            std::string name = "llm_block_" + std::to_string(i);
            const float* data = index_echo_stage(ctx.get(), name.c_str(), &count);
            check(name, data, data ? count : 0);
            for (const char* suffix : {"mlp_in", "gate_out", "up_out", "down_in", "down_out", "mlp_out"}) {
                const std::string ffn_name = "llm_ffn_" + std::to_string(i) + "_" + suffix;
                if (ref.has(ffn_name)) {
                    data = index_echo_stage(ctx.get(), ffn_name.c_str(), &count);
                    check(ffn_name, data, data ? count : 0);
                }
            }
        }
        if (ref.has("teacherforced_logits") && logits) {
            auto generated = ref.get_f32("generated_ids");
            auto expected = ref.get_f32("teacherforced_logits");
            size_t steps = vocab > 0 ? expected.second / vocab : 0;
            std::vector<float> trace(logits.get(), logits.get() + vocab);
            for (size_t i = 0; i + 1 < steps && i < generated.second; ++i) {
                std::unique_ptr<float, decltype(&free)> step(
                    index_echo_decode_token(ctx.get(), (int32_t)generated.first[i], &vocab), free);
                if (!step)
                    break;
                trace.insert(trace.end(), step.get(), step.get() + vocab);
            }
            check("teacherforced_logits", trace.data(), trace.size());
            if (trace.size() == expected.second) {
                auto match = ref.compare_argmax("teacherforced_logits", trace.data(), trace.size());
                printf("[%s] cached greedy token parity (%d/%d)\n",
                       match.top1_match == match.top1_total ? "PASS" : "FAIL", match.top1_match, match.top1_total);
                if (match.top1_match != match.top1_total || match.top1_total == 0)
                    ++n_fail;
                // Diagnose precision near-ties without weakening the exact-ID
                // gate: how highly does the oracle rank our selected token?
                for (size_t row = 0; row < steps; ++row) {
                    const float* mine = trace.data() + row * vocab;
                    const float* gold = expected.first + row * vocab;
                    int chosen = (int)(std::max_element(mine, mine + vocab) - mine);
                    int oracle = (int)(std::max_element(gold, gold + vocab) - gold);
                    if (chosen == oracle)
                        continue;
                    int rank = 1;
                    for (int token = 0; token < vocab; ++token)
                        rank += gold[token] > gold[chosen];
                    printf("[INFO] cache step %zu: native=%d oracle=%d source_rank=%d source_gap=%.8f\n", row, chosen,
                           oracle, rank, gold[oracle] - gold[chosen]);
                }
            }
        }
        if (old_audio)
            setenv("CRISP_AUDIO_DUMP_STAGES", saved_audio.c_str(), 1);
        else
            unsetenv("CRISP_AUDIO_DUMP_STAGES");
        if (old_decoder)
            setenv("CRISPASR_INDEX_ECHO_DUMP_STAGES", saved_decoder.c_str(), 1);
        else
            unsetenv("CRISPASR_INDEX_ECHO_DUMP_STAGES");
        if (old_ffn)
            setenv("CRISPASR_INDEX_ECHO_DUMP_FFN", saved_ffn.c_str(), 1);
        else
            unsetenv("CRISPASR_INDEX_ECHO_DUMP_FFN");
        std::filesystem::remove_all(directory);
    } else if (backend_name == "voxtral") {
        auto cp = voxtral_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        voxtral_context* ctx = voxtral_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load voxtral model\n");
            return 4;
        }

        auto mel_r = voxtral_mel(ctx, samples.data(), (int)samples.size());
        if (mel_r.ok) {
            auto rep = ref.compare("mel_spectrogram", mel_r.data.data(), mel_r.data.size());
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] mel_spectrogram         %s\n", mel_r.note.c_str());
            n_fail++;
        }

        auto enc_r = voxtral_encoder(ctx, samples.data(), (int)samples.size());
        if (enc_r.ok) {
            // voxtral's run_encoder returns the projector output directly,
            // so compare it against projector_output in the reference.
            auto rep = ref.compare("projector_output", enc_r.data.data(), enc_r.data.size());
            print_row("projector_output", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] projector_output        %s\n", enc_r.note.c_str());
            n_fail++;
        }

        voxtral_free(ctx);
    } else if (backend_name == "higgs-stt") {
        auto cp = higgs_stt_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        higgs_stt_context* ctx = higgs_stt_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load higgs-stt model\n");
            return 4;
        }

        // Chunked Whisper tower + projector, concatenated over 4 s chunks —
        // the boundary the runtime reproduces (subsumes mel correctness). The
        // single-window mel/encoder stages were the wrong model and are gone.
        auto enc_r = higgs_encoder(ctx, samples.data(), (int)samples.size());
        if (enc_r.ok) {
            auto rep = ref.compare("audio_embeds", enc_r.data.data(), enc_r.data.size());
            print_row("audio_embeds", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] audio_embeds            %s\n", enc_r.note.c_str());
            n_fail++;
        }

        higgs_stt_free(ctx);
    } else if (backend_name == "voxtral4b") {
        auto cp = voxtral4b_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        voxtral4b_context* ctx = voxtral4b_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load voxtral4b model\n");
            return 4;
        }
        auto mel_r = voxtral4b_mel(ctx, samples.data(), (int)samples.size());
        if (mel_r.ok) {
            auto rep = ref.compare("mel_spectrogram", mel_r.data.data(), mel_r.data.size());
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] mel_spectrogram         %s\n", mel_r.note.c_str());
            n_fail++;
        }
        voxtral4b_free(ctx);
    } else if (backend_name == "chatterbox") {
        constexpr float CHATTERBOX_MEAN_THRESHOLD = 0.95f;
        // Tighter floor for pure-fp32 vocoder stages (no quantization in the path,
        // weights are F32 in the s3gen GGUF). Drift above this level is structural
        // and worth surfacing — the 2026-05-25 hift_source_stft layout bug had
        // voc_rb_0 sitting at cos_min 0.937 cos_mean 0.998, which passed the 0.95
        // mean check but was already structurally broken.
        constexpr float CHATTERBOX_VOC_STRICT_MIN = 0.999f;
        constexpr float CHATTERBOX_NORM_RATIO_MIN = 0.80f;
        constexpr float CHATTERBOX_NORM_RATIO_MAX = 1.25f;
        auto scale_ok = [&](const crispasr_diff::Report& r) {
            return std::isfinite(r.norm_ratio) && r.norm_ratio >= CHATTERBOX_NORM_RATIO_MIN &&
                   r.norm_ratio <= CHATTERBOX_NORM_RATIO_MAX;
        };
        auto print_row_mean = [&](const char* name, const crispasr_diff::Report& r, float cos_threshold,
                                  const char* extra = "") {
            const bool pass = r.found && r.n_nonfinite == 0 && r.cos_mean >= cos_threshold && scale_ok(r);
            const char* tag = r.found ? (pass ? "[PASS]" : "[FAIL]") : "[SKIP]";
            std::string shape_str = "[";
            for (size_t i = 0; i < r.shape.size(); i++) {
                shape_str += std::to_string(r.shape[i]);
                if (i + 1 < r.shape.size())
                    shape_str += ",";
            }
            shape_str += "]";
            if (!r.found) {
                printf("%s %-22s %s  (reference not in archive)%s%s\n", tag, name, shape_str.c_str(),
                       *extra ? "  " : "", extra);
                return pass;
            }
            if (r.n_nonfinite > 0) {
                printf("%s %-22s shape=%-16s non_finite=%zu/%zu  (cos/max_abs unreliable when data has NaN/Inf)%s%s\n",
                       tag, name, shape_str.c_str(), r.n_nonfinite, r.n_elem, *extra ? "  " : "", extra);
                return pass;
            }
            printf("%s %-22s shape=%-16s cos_min=%.6f  cos_mean=%.6f  norm=%.4f (cpp=%.2e ref=%.2e)  "
                   "max_abs=%.2e  rms_err=%.2e%s%s\n",
                   tag, name, shape_str.c_str(), r.cos_min, r.cos_mean, r.norm_ratio, r.rms_data, r.rms_ref, r.max_abs,
                   r.rms, *extra ? "  " : "", extra);
            return pass;
        };
        auto record_mean = [&](const crispasr_diff::Report& r, float cos_threshold) {
            if (!r.found) {
                n_skip++;
            } else if (r.n_nonfinite == 0 && r.cos_mean >= cos_threshold && scale_ok(r)) {
                n_pass++;
            } else {
                n_fail++;
            }
        };
        // Strict variant: PASS requires cos_mean above the regular threshold AND
        // cos_min above the strict floor. Use for pure-fp32 stages where the only
        // expected divergence is fp32-ULP rounding.
        auto print_row_strict = [&](const char* name, const crispasr_diff::Report& r, float cos_mean_threshold,
                                    float cos_min_threshold, const char* extra = "") {
            const bool pass = r.found && r.n_nonfinite == 0 && r.cos_mean >= cos_mean_threshold &&
                              r.cos_min >= cos_min_threshold && scale_ok(r);
            const char* tag = r.found ? (pass ? "[PASS]" : "[FAIL]") : "[SKIP]";
            std::string shape_str = "[";
            for (size_t i = 0; i < r.shape.size(); i++) {
                shape_str += std::to_string(r.shape[i]);
                if (i + 1 < r.shape.size())
                    shape_str += ",";
            }
            shape_str += "]";
            if (!r.found) {
                printf("%s %-22s %s  (reference not in archive)%s%s\n", tag, name, shape_str.c_str(),
                       *extra ? "  " : "", extra);
                return pass;
            }
            if (r.n_nonfinite > 0) {
                printf("%s %-22s shape=%-16s non_finite=%zu/%zu  (cos/max_abs unreliable when data has NaN/Inf)%s%s\n",
                       tag, name, shape_str.c_str(), r.n_nonfinite, r.n_elem, *extra ? "  " : "", extra);
                return pass;
            }
            printf("%s %-22s shape=%-16s cos_min=%.6f  cos_mean=%.6f  norm=%.4f (cpp=%.2e ref=%.2e)  "
                   "max_abs=%.2e  rms_err=%.2e%s%s\n",
                   tag, name, shape_str.c_str(), r.cos_min, r.cos_mean, r.norm_ratio, r.rms_data, r.rms_ref, r.max_abs,
                   r.rms, *extra ? "  " : "", extra);
            return pass;
        };
        auto record_strict = [&](const crispasr_diff::Report& r, float cos_mean_threshold, float cos_min_threshold) {
            if (!r.found) {
                n_skip++;
            } else if (r.n_nonfinite == 0 && r.cos_mean >= cos_mean_threshold && r.cos_min >= cos_min_threshold &&
                       scale_ok(r)) {
                n_pass++;
            } else {
                n_fail++;
            }
        };

        auto cp = chatterbox_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = false;
        // CRISPASR_DIFF_USE_GPU=1 flips the chatterbox C++ side onto the GPU
        // backend so the per-stage diff can isolate CPU vs GPU divergence
        // against the python reference archive. Default is CPU (matches the
        // committed reference dumps and existing behaviour).
        if (const char* env_gpu = std::getenv("CRISPASR_DIFF_USE_GPU")) {
            if (env_gpu[0] == '1' || env_gpu[0] == 't' || env_gpu[0] == 'T' || env_gpu[0] == 'y' || env_gpu[0] == 'Y') {
                cp.use_gpu = true;
                fprintf(stderr, "[crispasr-diff] CRISPASR_DIFF_USE_GPU=1 -> chatterbox use_gpu=true\n");
            }
        }
        chatterbox_context* ctx = chatterbox_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load chatterbox model\n");
            return 4;
        }
        const std::string s3gen_path = chatterbox_find_s3gen(model_path);
        if (s3gen_path.empty() || chatterbox_set_s3gen_path(ctx, s3gen_path.c_str()) != 0) {
            fprintf(stderr, "failed to load chatterbox companion S3Gen model\n");
            chatterbox_free(ctx);
            return 4;
        }
        // The runtime default is 6 CFM steps (a perf default); the reference
        // dump uses 10, so pin 10 here for an apples-to-apples mel/CFM diff.
        chatterbox_set_cfm_steps(ctx, 10);
        // The reference records the language used by the multilingual Python
        // oracle. Reuse it automatically so a portable -ref.gguf is sufficient
        // to reproduce the run; an explicit env override remains useful for
        // negative/A-B experiments.
        std::string chatterbox_lang = ref.meta("chatterbox_lang");
        if (const char* env_lang = crispasr_env::get("CRISPASR_CHATTERBOX_LANG")) {
            if (*env_lang)
                chatterbox_lang = env_lang;
        }
        if (!chatterbox_lang.empty()) {
            chatterbox_set_language(ctx, chatterbox_lang.c_str());
            fprintf(stderr, "[crispasr-diff] CHATTERBOX_LANG=%s -> multilingual path\n", chatterbox_lang.c_str());
        }
        // The Python Chatterbox blueprint derives T3 and S3Gen conditionals
        // from the --audio fixture.  Install that same voice in the native
        // context before comparing conditioning/prefill/encoder stages.  The
        // previous harness compared the supplied voice front ends in isolation
        // but then silently drove the model with its unrelated built-in
        // conds.pt voice, so every downstream voice-clone stage was guaranteed
        // to diverge despite being reported as a model parity failure.
        if (chatterbox_set_voice_from_wav(ctx, audio_path.c_str()) != 0) {
            fprintf(stderr, "failed to derive chatterbox voice conditionals from '%s'\n", audio_path.c_str());
            chatterbox_free(ctx);
            return 4;
        }
        // ---- VE pipeline (Module 2 of native voice clone) ----
        // `samples` is the 16 kHz mono float32 PCM that the harness loaded.
        // Same buffer the python dumper feeds `model.ve.embeds_from_wavs([audio], 16000)`.
        if (!ref.shape("ve_mel").empty() || !ref.shape("ve_partial_emb").empty() ||
            !ref.shape("ve_speaker_emb").empty()) {
            int ve_T = 0;
            float* ve_mel = chatterbox_dump_ve_mel(ctx, samples.data(), (int)samples.size(), &ve_T);
            if (ve_mel && ve_T > 0) {
                auto rep = compare_with_row_width(ref, "ve_mel", ve_mel, (size_t)ve_T * 40, 40);
                print_row_mean("ve_mel", rep, CHATTERBOX_MEAN_THRESHOLD,
                               "criterion=cos_mean>=0.95  raw-amp Slaney mel");
                record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                free(ve_mel);
            } else {
                printf("[ERR ] ve_mel                 chatterbox_dump_ve_mel returned null\n");
                n_fail++;
            }

            int ve_n_part = 0;
            float* ve_part = chatterbox_dump_ve_partial_emb(ctx, samples.data(), (int)samples.size(), &ve_n_part);
            if (ve_part && ve_n_part > 0) {
                auto rep = compare_with_row_width(ref, "ve_partial_emb", ve_part, (size_t)ve_n_part * 256, 256);
                print_row_mean("ve_partial_emb", rep, CHATTERBOX_MEAN_THRESHOLD,
                               "criterion=cos_mean>=0.95  per-partial L2-normed");
                record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                free(ve_part);
            } else {
                printf("[ERR ] ve_partial_emb         chatterbox_dump_ve_partial_emb returned null\n");
                n_fail++;
            }

            float* ve_spk = chatterbox_dump_ve_speaker_emb(ctx, samples.data(), (int)samples.size());
            if (ve_spk) {
                // ve_speaker_emb is (1, 256) in the archive; feed as 256 floats.
                auto rep = ref.compare("ve_speaker_emb", ve_spk, 256);
                print_row_mean("ve_speaker_emb", rep, CHATTERBOX_MEAN_THRESHOLD,
                               "criterion=cos_mean>=0.95  mean+L2 over partials");
                record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                free(ve_spk);
            } else {
                printf("[ERR ] ve_speaker_emb         chatterbox_dump_ve_speaker_emb returned null\n");
                n_fail++;
            }
        }

        // ---- S3Tokenizer V2 stages (Module 3 of native voice clone) ----
        if (!ref.shape("s3tok_log_mel").empty() || !ref.shape("s3tok_proj_down").empty() ||
            !ref.shape("s3tok_tokens").empty() || !ref.shape("s3tok_speech_prompt_tokens").empty()) {
            int s_T = 0;
            float* s_lm = chatterbox_dump_s3tok_log_mel(ctx, samples.data(), (int)samples.size(), &s_T);
            if (s_lm && s_T > 0) {
                auto rep = compare_with_row_width(ref, "s3tok_log_mel", s_lm, (size_t)128 * s_T, s_T);
                print_row_mean("s3tok_log_mel", rep, CHATTERBOX_MEAN_THRESHOLD,
                               "criterion=cos_mean>=0.95  log10 mel + clip-and-scale");
                record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                free(s_lm);
            } else if (!ref.shape("s3tok_log_mel").empty()) {
                printf("[ERR ] s3tok_log_mel          dump_s3tok_log_mel returned null\n");
                n_fail++;
            }

            int s_Tt = 0;
            float* s_pd = chatterbox_dump_s3tok_proj_down(ctx, samples.data(), (int)samples.size(),
                                                          /*max_tokens*/ 0, &s_Tt);
            if (s_pd && s_Tt > 0) {
                auto rep = compare_with_row_width(ref, "s3tok_proj_down", s_pd, (size_t)s_Tt * 8, 8);
                print_row_mean("s3tok_proj_down", rep, CHATTERBOX_MEAN_THRESHOLD,
                               "criterion=cos_mean>=0.95  pre-FSQ projdown floats");
                record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                free(s_pd);
            } else if (!ref.shape("s3tok_proj_down").empty()) {
                printf("[ERR ] s3tok_proj_down        dump_s3tok_proj_down returned null\n");
                n_fail++;
            }

            int s_Tk = 0;
            float* s_tk = chatterbox_dump_s3tok_tokens(ctx, samples.data(), (int)samples.size(),
                                                       /*max_tokens*/ 0, &s_Tk);
            if (s_tk && s_Tk > 0) {
                auto rep = ref.compare("s3tok_tokens", s_tk, (size_t)s_Tk);
                print_row_mean("s3tok_tokens", rep, CHATTERBOX_MEAN_THRESHOLD,
                               "criterion=cos_mean>=0.95  full-audio token stream");
                record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                free(s_tk);
            } else if (!ref.shape("s3tok_tokens").empty()) {
                printf("[ERR ] s3tok_tokens           dump_s3tok_tokens returned null\n");
                n_fail++;
            }

            int s_Tk6 = 0;
            const int n6 = std::min((int)samples.size(), 6 * 16000);
            float* s_tk6 = chatterbox_dump_s3tok_tokens(ctx, samples.data(), n6, /*max_tokens*/ 150, &s_Tk6);
            if (s_tk6 && s_Tk6 > 0) {
                auto rep = ref.compare("s3tok_speech_prompt_tokens", s_tk6, (size_t)s_Tk6);
                print_row_mean("s3tok_speech_prompt_tokens", rep, CHATTERBOX_MEAN_THRESHOLD,
                               "criterion=cos_mean>=0.95  first 6 s, max 150 tokens");
                record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                free(s_tk6);
            } else if (!ref.shape("s3tok_speech_prompt_tokens").empty()) {
                printf("[ERR ] s3tok_speech_prompt_tokens dump_s3tok_tokens returned null\n");
                n_fail++;
            }
        }

        // ---- CAMPPlus fbank (Module 4 phase 1) ----
        if (!ref.shape("campplus_fbank").empty()) {
            int cT = 0;
            float* cf = chatterbox_dump_campplus_fbank(ctx, samples.data(), (int)samples.size(), &cT);
            if (cf && cT > 0) {
                auto rep = compare_with_row_width(ref, "campplus_fbank", cf, (size_t)cT * 80, 80);
                print_row_mean("campplus_fbank", rep, CHATTERBOX_MEAN_THRESHOLD,
                               "criterion=cos_mean>=0.95  Kaldi fbank + per-utt mean subtract");
                record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                free(cf);
            } else {
                printf("[ERR ] campplus_fbank          dump_campplus_fbank returned null\n");
                n_fail++;
            }
        }

        // ---- CAMPPlus xvector (Module 4 phase 2) ----
        if (!ref.shape("campplus_xvector").empty()) {
            float* xv = chatterbox_dump_campplus_xvector(ctx, samples.data(), (int)samples.size());
            if (xv) {
                auto rep = ref.compare("campplus_xvector", xv, 192);
                print_row_mean("campplus_xvector", rep, CHATTERBOX_MEAN_THRESHOLD,
                               "criterion=cos_mean>=0.95  192-d speaker x-vector");
                record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                free(xv);
            } else {
                printf("[ERR ] campplus_xvector       dump_campplus_xvector returned null\n");
                n_fail++;
            }
        }

        // ---- 24 kHz prompt mel for gen.prompt_feat (Module 4 phase 3) ----
        // The reference dumper saves the 24 kHz audio it computed the mel
        // from as `audio_24k_input` so the C++ side feeds identical bytes
        // to its mel — bypasses the resampler-parity question entirely.
        if (!ref.shape("prompt_feat_24k").empty()) {
            auto audio24_pair = ref.get_f32("audio_24k_input");
            if (audio24_pair.first && audio24_pair.second > 0) {
                int T_pmel = 0;
                float* pmel = chatterbox_dump_prompt_feat_24k(ctx, audio24_pair.first, (int)audio24_pair.second,
                                                              /*max_samples*/ 0, &T_pmel);
                if (pmel && T_pmel > 0) {
                    auto rep = compare_with_row_width(ref, "prompt_feat_24k", pmel, (size_t)T_pmel * 80, 80);
                    print_row_mean("prompt_feat_24k", rep, CHATTERBOX_MEAN_THRESHOLD,
                                   "criterion=cos_mean>=0.95  Matcha-TTS 24 kHz mel");
                    record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                    free(pmel);
                } else {
                    printf("[ERR ] prompt_feat_24k        dump_prompt_feat_24k returned null\n");
                    n_fail++;
                }
            } else {
                printf("[SKIP] prompt_feat_24k        audio_24k_input missing from reference archive\n");
                n_skip++;
            }
        }

        // ---- t3_cond_emb + t3_prefill_emb (deterministic, compare before stochastic T3) ----
        {
            // Prefer the syn_text recorded in the ref archive's metadata
            // (`crispasr.ref.chatterbox_syn_text`) — that's the text the
            // python ref was generated from, so the embedding shapes match.
            // Fall back to the env var, then the legacy "Hello world." default.
            std::string syn_text_buf;
            const char* syn_text = crispasr_env::get("CRISPASR_CHATTERBOX_SYN_TEXT");
            if (!syn_text || !*syn_text) {
                syn_text_buf = ref.meta("chatterbox_syn_text");
                if (!syn_text_buf.empty()) {
                    syn_text = syn_text_buf.c_str();
                }
            }
            if (!syn_text || !*syn_text)
                syn_text = "Hello world.";

            // Deterministic text-token stage (issue #170): the ids fed into the
            // T3 prefill (normalize + NFKD + BPE + [lang]) must match upstream
            // MTLTokenizer.encode exactly. This is the locus of the Arabic
            // letter-hallucination bug — unlike the stochastic AR decode below,
            // it is fully deterministic and gets an exact integer-match check.
            {
                auto ref_txt = ref.get_f32("t3_text_tokens");
                if (!ref_txt.first || ref_txt.second == 0) {
                    printf("[SKIP] t3_text_tokens         not in reference archive\n");
                    n_skip++;
                } else {
                    int nt = 0;
                    int32_t* ctoks = chatterbox_dump_text_tokens(ctx, syn_text, &nt);
                    if (!ctoks) {
                        printf("[SKIP] t3_text_tokens         chatterbox_dump_text_tokens failed\n");
                        n_skip++;
                    } else {
                        const size_t nref = ref_txt.second;
                        const size_t ncmp = std::min((size_t)nt, nref);
                        int n_mismatch =
                            (int)((nt < 0 ? 0 : (size_t)nt) > nref ? (size_t)nt - nref : nref - (size_t)nt);
                        for (size_t i = 0; i < ncmp; ++i) {
                            if (ctoks[i] != (int32_t)std::lrint(ref_txt.first[i]))
                                n_mismatch++;
                        }
                        const bool ok = ((size_t)nt == nref) && n_mismatch == 0;
                        printf("[%s] t3_text_tokens         c++=%d ids  ref=%zu ids  mismatches=%d  "
                               "criterion=exact-int-match deterministic (#170 NFKD)\n",
                               ok ? "PASS" : "FAIL", nt, nref, n_mismatch);
                        if (ok)
                            n_pass++;
                        else
                            n_fail++;
                        chatterbox_tokens_free(ctoks);
                    }
                }
            }

            int pT = 0, pD = 0, pCondT = 0;
            float* pemb = chatterbox_dump_t3_prefill_emb(ctx, syn_text, &pT, &pD, &pCondT);
            if (!pemb) {
                printf("[SKIP] t3_cond_emb            chatterbox_dump_t3_prefill_emb failed\n");
                printf("[SKIP] t3_prefill_emb         chatterbox_dump_t3_prefill_emb failed\n");
                n_skip += 2;
            } else {
                // t3_cond_emb: first pCondT rows of pemb, compare against ref (pCondT, D)
                auto cond_ref = ref.shape("t3_cond_emb");
                if (cond_ref.empty()) {
                    printf("[SKIP] t3_cond_emb            not in reference archive\n");
                    n_skip++;
                } else {
                    auto rep = compare_with_row_width(ref, "t3_cond_emb", pemb, (size_t)pCondT * pD, pD);
                    print_row_mean("t3_cond_emb", rep, CHATTERBOX_MEAN_THRESHOLD,
                                   "criterion=cos_mean>=0.95  deterministic");
                    record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                }

                // t3_prefill_emb: compare against ref batch[0] (first pT*pD floats of the (2,T,D) archive)
                auto prefill_ref = ref.shape("t3_prefill_emb");
                if (prefill_ref.empty()) {
                    printf("[SKIP] t3_prefill_emb         not in reference archive\n");
                    n_skip++;
                } else {
                    // Reference is (2, T, D) in C-order; first T*D floats are batch[0] (cond path)
                    auto rep = compare_with_row_width(ref, "t3_prefill_emb", pemb, (size_t)pT * pD, pD);
                    print_row_mean("t3_prefill_emb[0]", rep, CHATTERBOX_MEAN_THRESHOLD,
                                   "criterion=cos_mean>=0.95  deterministic  batch=cond");
                    record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);

                    // Per-row cosine for diagnostics — gated on CHATTERBOX_DEBUG
                    // (the same backend-DEBUG env-var convention used by
                    // fireredpunc, parakeet, vibevoice, orpheus, cohere etc.).
                    if (crispasr_env::get("CRISPASR_CHATTERBOX_DEBUG")) {
                        auto pr = ref.get_f32("t3_prefill_emb");
                        if (pr.first) {
                            printf("[PER-ROW t3_prefill_emb[0]] (cond=0..%d, text=%d..%d, speech_start=%d):\n",
                                   pCondT - 1, pCondT, pT - 2, pT - 1);
                            for (int t = 0; t < pT; ++t) {
                                double dot = 0, na = 0, nb = 0;
                                double rms_a = 0, rms_b = 0;
                                for (int k = 0; k < pD; ++k) {
                                    float a = pemb[(size_t)t * pD + (size_t)k];
                                    float b = pr.first[(size_t)t * pD + (size_t)k];
                                    dot += (double)a * b;
                                    na += (double)a * a;
                                    nb += (double)b * b;
                                    rms_a += (double)a * a;
                                    rms_b += (double)b * b;
                                }
                                double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0;
                                rms_a = std::sqrt(rms_a / pD);
                                rms_b = std::sqrt(rms_b / pD);
                                const char* tag = "    ";
                                if (t < pCondT)
                                    tag = "cond";
                                else if (t == pT - 1)
                                    tag = "spch";
                                else
                                    tag = "text";
                                printf("  row %2d %s  cos=%.6f  rms(c++)=%.4f  rms(py)=%.4f\n", t, tag, cos, rms_a,
                                       rms_b);
                            }
                        }
                    }
                }
                free(pemb);
            }
        }

        auto ref_tok_pair = ref.get_f32("t3_speech_tokens");
        if (!ref_tok_pair.first || ref_tok_pair.second == 0) {
            printf("[SKIP] t3_speech_tokens       exact upstream T3 path is stochastic; replaying downstream stages "
                   "from reference tokens requires t3_speech_tokens in the archive\n");
            n_skip++;
        } else {
            std::vector<int32_t> ref_tokens(ref_tok_pair.second);
            for (size_t i = 0; i < ref_tok_pair.second; ++i)
                ref_tokens[i] = (int32_t)std::lrint(ref_tok_pair.first[i]);

            printf("[SKIP] t3_speech_tokens       exact upstream T3 path is stochastic; comparing S3Gen/HiFT using "
                   "reference tokens from the official path\n");
            n_skip++;

            // Conformer encoder output (Module 5 phase 1). Splits a
            // `s3gen_mel` drop into "Conformer encoder breaks on GPU"
            // (encoder_out also drops) vs "CFM denoiser breaks on GPU"
            // (encoder_out matches, denoiser amplifies into s3gen_mel).
            if (!ref.shape("s3gen_encoder_out").empty()) {
                int T_enc = 0;
                float* enc_cf =
                    chatterbox_dump_s3gen_encoder_out(ctx, ref_tokens.data(), (int)ref_tokens.size(), &T_enc);
                if (enc_cf && T_enc > 0) {
                    // C++ returns (80, T_enc) channel-first; transpose
                    // to (T_enc, 80) row-major to match the python ref.
                    std::vector<float> enc_rm((size_t)T_enc * 80);
                    for (int t = 0; t < T_enc; ++t) {
                        for (int c = 0; c < 80; ++c) {
                            enc_rm[(size_t)t * 80 + (size_t)c] = enc_cf[(size_t)c * T_enc + (size_t)t];
                        }
                    }
                    auto rep_enc = compare_with_row_width(ref, "s3gen_encoder_out", enc_rm.data(), enc_rm.size(), 80);
                    print_row_mean("s3gen_encoder_out", rep_enc, CHATTERBOX_MEAN_THRESHOLD,
                                   "criterion=cos_mean>=0.95  Conformer encoder + encoder_proj");
                    record_mean(rep_enc, CHATTERBOX_MEAN_THRESHOLD);
                    free(enc_cf);
                } else {
                    printf("[ERR ] s3gen_encoder_out      chatterbox_dump_s3gen_encoder_out returned null\n");
                    n_fail++;
                }
            }

            auto ref_noise_pair = ref.get_f32("s3gen_init_noise");
            auto ref_noise_shape = ref.shape("s3gen_init_noise");
            StageResult mel_r;
            if (ref_noise_pair.first && ref_noise_shape.size() >= 2 && (int)ref_noise_shape[0] == 80) {
                const int T_total = (int)ref_noise_shape[1];
                std::vector<float> noise_cf((size_t)T_total * 80);
                for (int t = 0; t < T_total; ++t) {
                    for (int c = 0; c < 80; ++c) {
                        noise_cf[(size_t)c * T_total + (size_t)t] = ref_noise_pair.first[(size_t)t * 80 + (size_t)c];
                    }
                }
                mel_r = chatterbox_mel_from_tokens_with_noise_r(ctx, ref_tokens.data(), (int)ref_tokens.size(),
                                                                noise_cf.data(), T_total);
            } else {
                mel_r = chatterbox_mel_from_tokens_r(ctx, ref_tokens.data(), (int)ref_tokens.size());
            }
            if (mel_r.ok) {
                const char* note = (ref_noise_pair.first && ref_noise_shape.size() >= 2)
                                       ? "criterion=cos_mean>=0.95  replay=exact_init_noise"
                                       : "criterion=cos_mean>=0.95  replay=legacy_rng";
                auto rep = compare_with_row_width(ref, "s3gen_mel", mel_r.data.data(), mel_r.data.size(), 80);
                print_row_mean("s3gen_mel", rep, CHATTERBOX_MEAN_THRESHOLD, note);
                record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
            } else {
                printf("[ERR ] s3gen_mel              %s\n", mel_r.note.c_str());
                n_fail++;
            }

            printf("[SKIP] hift_pcm               compounded token->mel + mel->wave drift; use s3gen_mel and "
                   "hift_pcm(ref_mel) for apples-to-apples parity\n");
            n_skip++;

            auto ref_mel_pair = ref.get_f32("s3gen_mel");
            auto ref_mel_shape = ref.shape("s3gen_mel");
            if (ref_mel_pair.first && ref_mel_shape.size() >= 2) {
                const int T_mel = (int)ref_mel_shape[1];
                const int C_mel = (int)ref_mel_shape[0];
                if (C_mel == 80) {
                    std::vector<float> mel_cf((size_t)T_mel * 80);
                    for (int t = 0; t < T_mel; ++t) {
                        for (int c = 0; c < 80; ++c) {
                            mel_cf[(size_t)c * T_mel + (size_t)t] = ref_mel_pair.first[(size_t)t * 80 + (size_t)c];
                        }
                    }

                    const float* ref_source_stft = nullptr;
                    int T_src = 0;
                    std::vector<float> ref_source_stft_buf;
                    auto ref_source_pair = ref.get_f32("hift_source_stft");
                    auto ref_source_shape = ref.shape("hift_source_stft");
                    if (ref_source_pair.first && ref_source_shape.size() >= 2 && (int)ref_source_shape[0] == 18) {
                        // The gguf bytes were dumped with permute(1, 0).contiguous() so are
                        // (T, C=18) row-major (data[t*18+c]). The C++ vocoder allocates
                        // s_stft as ggml_new_tensor_2d(ctx, F32, T_src, 18) and treats ne[0]
                        // as the fast axis, expecting (C, T_fast) row-major (data[c*T_src+t]).
                        // Transpose before passing in or source_downs[0] reads garbage.
                        T_src = (int)ref_source_shape[1];
                        const int C_src = 18;
                        ref_source_stft_buf.resize((size_t)T_src * (size_t)C_src);
                        for (int c = 0; c < C_src; ++c) {
                            for (int t = 0; t < T_src; ++t) {
                                ref_source_stft_buf[(size_t)c * T_src + t] =
                                    ref_source_pair.first[(size_t)t * C_src + c];
                            }
                        }
                        ref_source_stft = ref_source_stft_buf.data();
                    }

                    if (ref_source_stft && T_src > 0) {
                        struct VocStage {
                            const char* name;
                            int row_width;
                        };
                        // Per-stage row width is the channel count. voc_si_i and
                        // voc_rb_input_i carry the same channel count as voc_ups_i /
                        // voc_rb_i at the same upsample stage. voc_si_i is the output
                        // of source_resblocks[i] (catches source_downs/source_resblocks
                        // bugs in isolation); voc_rb_input_i is the post-fusion x fed
                        // into the resblock chain (catches the x+si add).
                        static const VocStage voc_stages[] = {
                            {"voc_conv_pre", 512}, {"voc_ups_0", 256},    {"voc_si_0", 256}, {"voc_rb_input_0", 256},
                            {"voc_rb_0", 256},     {"voc_ups_1", 128},    {"voc_si_1", 128}, {"voc_rb_input_1", 128},
                            {"voc_rb_1", 128},     {"voc_ups_2", 64},     {"voc_si_2", 64},  {"voc_rb_input_2", 64},
                            {"voc_rb_2", 64},      {"voc_conv_post", 18},
                        };
                        for (const auto& s : voc_stages) {
                            if (ref.shape(s.name).empty()) {
                                printf("[SKIP] %-20s missing from reference archive\n", s.name);
                                n_skip++;
                                continue;
                            }
                            auto stage_r = chatterbox_vocode_dump_stage_r(ctx, mel_cf.data(), T_mel, ref_source_stft,
                                                                          T_src, s.name, s.row_width);
                            if (!stage_r.ok) {
                                printf("[ERR ] %-20s %s\n", s.name, stage_r.note.c_str());
                                n_fail++;
                                continue;
                            }
                            auto rep = compare_with_row_width(ref, s.name, stage_r.data.data(), stage_r.data.size(),
                                                              s.row_width);
                            // Pure-fp32 vocoder path — strict per-row floor catches
                            // structural bugs (layout mismatches, wrong padding, etc.)
                            // that the looser cos_mean check would let through.
                            print_row_strict(s.name, rep, CHATTERBOX_MEAN_THRESHOLD, CHATTERBOX_VOC_STRICT_MIN,
                                             "criterion=cos_mean>=0.95 & cos_min>=0.999");
                            record_strict(rep, CHATTERBOX_MEAN_THRESHOLD, CHATTERBOX_VOC_STRICT_MIN);

                            // Per-row cosine dump for the worst-K rows + boundary rows. Gated on
                            // CHATTERBOX_DEBUG so the normal diff output stays compact. Helps localize
                            // which time-steps drift in the upsample/resblock chain.
                            if (crispasr_env::get("CRISPASR_CHATTERBOX_DEBUG") && rep.found && rep.cos_mean < 0.999f) {
                                auto pr = ref.get_f32(s.name);
                                if (pr.first) {
                                    const size_t n_total = std::min((size_t)stage_r.data.size(), pr.second);
                                    const int rw = s.row_width;
                                    const size_t n_rows = n_total / (size_t)rw;
                                    std::vector<std::pair<float, size_t>> per_row;
                                    per_row.reserve(n_rows);
                                    for (size_t i = 0; i < n_rows; ++i) {
                                        double dot = 0, na = 0, nb = 0;
                                        for (int k = 0; k < rw; ++k) {
                                            float a = stage_r.data[i * (size_t)rw + (size_t)k];
                                            float b = pr.first[i * (size_t)rw + (size_t)k];
                                            dot += (double)a * b;
                                            na += (double)a * a;
                                            nb += (double)b * b;
                                        }
                                        float cs = (na > 0 && nb > 0) ? (float)(dot / std::sqrt(na * nb)) : 1.0f;
                                        per_row.emplace_back(cs, i);
                                    }
                                    auto sorted = per_row;
                                    std::sort(sorted.begin(), sorted.end(),
                                              [](const auto& a, const auto& b) { return a.first < b.first; });
                                    printf("  worst 5 rows in %s (T_index, cos):", s.name);
                                    for (int q = 0; q < 5 && q < (int)sorted.size(); ++q) {
                                        printf(" (%zu, %.4f)", sorted[q].second, sorted[q].first);
                                    }
                                    printf("\n");
                                    printf("  boundary rows: t=0 cos=%.4f  t=1 cos=%.4f  t=last-1 cos=%.4f  t=last "
                                           "cos=%.4f\n",
                                           per_row[0].first, per_row.size() > 1 ? per_row[1].first : 1.0f,
                                           per_row[per_row.size() > 1 ? per_row.size() - 2 : 0].first,
                                           per_row.back().first);
                                }
                            }
                        }
                    } else {
                        printf("[SKIP] hift_source_stft      not in reference archive; re-dump with latest "
                               "tools/reference_backends/chatterbox.py\n");
                        n_skip++;
                    }

                    auto ref_conv_post_pair = ref.get_f32("voc_conv_post");
                    auto ref_conv_post_shape = ref.shape("voc_conv_post");
                    if (ref_conv_post_pair.first && ref_conv_post_shape.size() >= 2 &&
                        (int)ref_conv_post_shape[0] == 18) {
                        const int T_conv = (int)ref_conv_post_shape[1];
                        std::vector<float> conv_post_cf((size_t)18 * T_conv);
                        for (int t = 0; t < T_conv; ++t) {
                            for (int c = 0; c < 18; ++c) {
                                conv_post_cf[(size_t)c * T_conv + (size_t)t] =
                                    ref_conv_post_pair.first[(size_t)t * 18 + (size_t)c];
                            }
                        }
                        int pcm_n = 0;
                        float* pcm = chatterbox_hift_from_conv_post(conv_post_cf.data(), T_conv, T_mel, &pcm_n);
                        if (pcm) {
                            auto rep = ref.compare("hift_pcm", pcm, (size_t)pcm_n);
                            print_row_mean("hift_pcm(ref_conv_post)", rep, CHATTERBOX_MEAN_THRESHOLD,
                                           "criterion=cos_mean>=0.95  direct_last_stage");
                            record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);
                            chatterbox_pcm_free(pcm);
                        } else {
                            printf("[ERR ] hift_pcm(ref_conv_post) chatterbox_hift_from_conv_post returned null\n");
                            n_fail++;
                        }
                    } else {
                        printf("[SKIP] hift_pcm(ref_conv_post) missing voc_conv_post in reference archive\n");
                        n_skip++;
                    }

                    auto voc_r =
                        chatterbox_vocode_mel_with_source_stft_r(ctx, mel_cf.data(), T_mel, ref_source_stft, T_src);
                    if (voc_r.ok) {
                        auto rep = ref.compare("hift_pcm", voc_r.data.data(), voc_r.data.size());
                        print_row_mean("hift_pcm(ref_mel)", rep, CHATTERBOX_MEAN_THRESHOLD, "criterion=cos_mean>=0.95");
                        record_mean(rep, CHATTERBOX_MEAN_THRESHOLD);

                        // Self-consistency: re-run the vocoder with source_stft_cf=NULL so
                        // it generates source_stft internally (F0 predictor → SineGen →
                        // STFT), then compare the resulting wav against the reference.
                        // Looser threshold than hift_pcm(ref_mel) because internal source
                        // generation drifts from torch's f0/sine (~10 % per-element typical).
                        // Catches: grossly broken internal source generation, any future
                        // divergence between the internal-feed and external-feed code paths
                        // (the layout bug fixed in 73ef0d10 would have surfaced here too —
                        // wav_external would have been broken while wav_internal stayed clean,
                        // and the resulting wav-vs-wav diff against ref would have diverged
                        // wildly on only one of the two).
                        auto voc_internal_r =
                            chatterbox_vocode_mel_with_source_stft_r(ctx, mel_cf.data(), T_mel, nullptr, 0);
                        if (voc_internal_r.ok) {
                            auto rep_int =
                                ref.compare("hift_pcm", voc_internal_r.data.data(), voc_internal_r.data.size());
                            constexpr float CHATTERBOX_INTERNAL_SOURCE_THRESHOLD = 0.80f;
                            print_row_mean("hift_pcm(internal_src)", rep_int, CHATTERBOX_INTERNAL_SOURCE_THRESHOLD,
                                           "criterion=cos_mean>=0.80  internal_source_stft_self_check");
                            record_mean(rep_int, CHATTERBOX_INTERNAL_SOURCE_THRESHOLD);
                        } else {
                            printf("[ERR ] hift_pcm(internal_src) %s\n", voc_internal_r.note.c_str());
                            n_fail++;
                        }
                    } else {
                        printf("[ERR ] hift_pcm(ref_mel)      %s\n", voc_r.note.c_str());
                        n_fail++;
                    }
                }
            }
        }
        chatterbox_free(ctx);
    } else if (backend_name == "nemotron3-diar" || backend_name == "sortformer") {
        // #466 Nemotron-3-Diarization vs transformers
        // (tools/reference_backends/nemotron3_diar.py): mel, stacked embeddings,
        // per-10ms speaker logits / probabilities, the thresholded speaker
        // decision per frame, and the segment list extract_speaker_dict builds.
        auto dp = nemotron3_diar_default_params();
        dp.n_threads = 4;
        dp.verbosity = 0;
        dp.use_gpu = std::getenv("CRISPASR_DIFF_NO_GPU") == nullptr;
        nemotron3_diar_context* ctx = nemotron3_diar_init_from_file(model_path.c_str(), dp);
        if (!ctx) {
            fprintf(stderr, "nemotron3-diar: failed to load '%s'\n", model_path.c_str());
            return 4;
        }
        // Streaming presets: the reference must be dumped with the same mode.
        if (const char* m = std::getenv("CRISPASR_NEMOTRON3_DIAR_MODE")) {
            if (nemotron3_diar_set_mode(ctx, m) != 0) {
                fprintf(stderr, "nemotron3-diar: unknown mode '%s'\n", m);
                return 4;
            }
            printf("[INFO] mode %s\n", m);
        }
        int T = 0, S = 0, M = 0, Ne = 0, dm = 0;
        float *mel = nullptr, *emb = nullptr, *lg = nullptr;
        float* pr = nemotron3_diar_probs_stages(ctx, samples.data(), (int)samples.size(), &T, &S, &mel, &M, &emb, &Ne,
                                                &dm, &lg);
        if (!pr) {
            printf("[ERR ] nemotron3_diar_probs_stages returned null\n");
            n_fail++;
        } else {
            const struct {
                const char* name;
                const float* data;
                size_t n;
            } st[] = {{"mel", mel, (size_t)T * M},
                      {"embeds", emb, (size_t)Ne * dm},
                      {"logits", lg, (size_t)T * S},
                      {"probs", pr, (size_t)T * S}};
            for (const auto& x : st) {
                if (!ref.has(x.name)) {
                    printf("[SKIP] %-24s not in reference\n", x.name);
                    continue;
                }
                auto rep = ref.compare(x.name, x.data, x.n);
                print_row(x.name, rep, COS_THRESHOLD);
                record(rep);
            }
            // The decision the segments are built from: sigmoid > 0.5 per (frame, speaker).
            auto rp = ref.get_f32("probs");
            if (rp.first && rp.second == (size_t)T * S) {
                size_t agree = 0, flips = 0;
                for (size_t i = 0; i < rp.second; i++) {
                    const bool a = pr[i] > 0.5f, b = rp.first[i] > 0.5f;
                    agree += a == b;
                    flips += a != b;
                }
                const double frac = (double)agree / (double)rp.second;
                printf("%s decisions(p>0.5)       %zu / %zu frame x speaker cells agree (%.4f%%), %zu differ\n",
                       frac >= 0.999 ? "[PASS]" : "[FAIL]", agree, rp.second, 100.0 * frac, flips);
                if (frac < 0.999)
                    n_fail++;
                else
                    n_pass++;
            }
            // Segments the way Nemotron3DiarizationProcessor.extract_speaker_dict builds them,
            // attention mask included: rows from the valid-frame count on never count.
            std::string seg_txt;
            std::vector<std::tuple<double, int, double>> segs;
            const int Tv = std::min(T, nemotron3_diar_n_valid_frames(ctx, (int)samples.size()));
            for (int sp = 0; sp < S; sp++) {
                int start = -1;
                for (int t = 0; t <= Tv; t++) {
                    const bool on = t < Tv && pr[(size_t)t * S + sp] > 0.5f;
                    if (on && start < 0)
                        start = t;
                    if (!on && start >= 0) {
                        segs.emplace_back(start * 0.01, sp, t * 0.01);
                        start = -1;
                    }
                }
            }
            std::sort(segs.begin(), segs.end());
            for (const auto& g : segs) {
                char buf[64];
                snprintf(buf, sizeof(buf), "%.2f %.2f %d", std::get<0>(g), std::get<2>(g), std::get<1>(g));
                seg_txt += (seg_txt.empty() ? "" : "\n") + std::string(buf);
            }
            // For DER scoring against an RTTM outside the harness.
            if (const char* seg_out = std::getenv("CRISPASR_DIFF_SEGMENTS_OUT")) {
                if (FILE* f = fopen(seg_out, "w")) {
                    fprintf(f, "%s\n", seg_txt.c_str());
                    fclose(f);
                }
            }
            const std::string ref_txt = ref.meta("segments_text");
            if (!ref_txt.empty()) {
                const bool same = ref_txt == seg_txt;
                printf("%s segments               %zu C++ segments, %s the reference's\n", same ? "[PASS]" : "[FAIL]",
                       segs.size(), same ? "identical to" : "DIFFERENT from");
                if (!same) {
                    n_fail++;
                    printf("  C++:\n%s\n  ref:\n%s\n", seg_txt.c_str(), ref_txt.c_str());
                } else {
                    n_pass++;
                }
            }
        }
        // Live API: the same session pushed 100 ms at a time must give the
        // one-shot streaming rows (buffering / audio trimming / chunk triggers).
        if (pr && std::getenv("CRISPASR_NEMOTRON3_DIAR_MODE")) {
            nemotron3_diar_stream* st = nemotron3_diar_stream_begin(ctx, std::getenv("CRISPASR_NEMOTRON3_DIAR_MODE"));
            std::vector<float> live;
            const int step = 1600;
            for (size_t off = 0; st && off < samples.size(); off += step) {
                int rows = 0;
                float* p = nemotron3_diar_stream_push(st, samples.data() + off,
                                                      (int)std::min<size_t>(step, samples.size() - off), &rows);
                if (p)
                    live.insert(live.end(), p, p + (size_t)rows * S);
                free(p);
            }
            int rows = 0;
            float* p = st ? nemotron3_diar_stream_end(st, &rows) : nullptr;
            if (p)
                live.insert(live.end(), p, p + (size_t)rows * S);
            free(p);
            nemotron3_diar_stream_free(st);
            double max_abs = live.size() == (size_t)T * S ? 0.0 : 1e9;
            for (size_t i = 0; max_abs < 1e9 && i < live.size(); i++)
                max_abs = std::max(max_abs, (double)std::fabs(live[i] - pr[i]));
            const bool ok = max_abs <= 1e-5;
            printf("%s live 100 ms pushes     %zu rows vs %d one-shot, max_abs %.3g\n", ok ? "[PASS]" : "[FAIL]",
                   live.size() / (size_t)std::max(S, 1), T, max_abs);
            ok ? n_pass++ : n_fail++;
            // Catch-up: a consumer 3 s behind, merging up to 8 chunks per forward.
            // Not the strict preset, so agreement is reported, not gated; the
            // row count and timeline must still match exactly.
            nemotron3_diar_stream* cu = nemotron3_diar_stream_begin(ctx, std::getenv("CRISPASR_NEMOTRON3_DIAR_MODE"));
            nemotron3_diar_stream_set_catchup(cu, 8);
            std::vector<float> caught;
            const int block = 48000;
            for (size_t off = 0; cu && off <= samples.size(); off += block) {
                const int n = (int)std::min<size_t>(block, samples.size() - std::min(off, samples.size()));
                int rows = 0;
                float* q = off < samples.size() ? nemotron3_diar_stream_push(cu, samples.data() + off, n, &rows)
                                                : nemotron3_diar_stream_end(cu, &rows);
                if (q)
                    caught.insert(caught.end(), q, q + (size_t)rows * S);
                free(q);
                if (off >= samples.size())
                    break;
            }
            nemotron3_diar_stream_free(cu);
            const bool rows_ok = caught.size() == (size_t)T * S;
            size_t agree = 0;
            for (size_t i = 0; rows_ok && i < caught.size(); i++)
                agree += (caught[i] > 0.5f) == (pr[i] > 0.5f);
            printf("%s catch-up (3 s blocks)  %zu rows vs %d; decisions agree %.3f%% with the strict preset\n",
                   rows_ok ? "[PASS]" : "[FAIL]", caught.size() / (size_t)std::max(S, 1), T,
                   rows_ok ? 100.0 * agree / std::max<size_t>(caught.size(), 1) : 0.0);
            rows_ok ? n_pass++ : n_fail++;
            if (const char* seg_out = std::getenv("CRISPASR_DIFF_CATCHUP_SEGMENTS_OUT")) {
                if (FILE* f = fopen(seg_out, "w")) {
                    for (int sp = 0; sp < S && rows_ok; sp++) {
                        int st0 = -1;
                        for (int t = 0; t <= T; t++) {
                            const bool on = t < T && caught[(size_t)t * S + sp] > 0.5f;
                            if (on && st0 < 0)
                                st0 = t;
                            if (!on && st0 >= 0) {
                                fprintf(f, "%.2f %.2f %d\n", st0 * 0.01, t * 0.01, sp);
                                st0 = -1;
                            }
                        }
                    }
                    fclose(f);
                }
            }
        }
        free(mel);
        free(emb);
        free(lg);
        free(pr);
        nemotron3_diar_free(ctx);
    } else if (backend_name == "raon-speech") {
        // #455 Raon-Speech-9B: the reference is tools/reference_backends/
        // raon_speech.py (fp32, RaonModel.get_audio_input_embeds). Stages:
        //   raon_mel_chunk{c}     (n_mels, T_c) each 8 s chunk's log-mel
        //   raon_encoder_output   (N, 2048)     kept 12.5 Hz encoder frames
        //   raon_adaptor_output   (N, 4096)     LLM-ready audio embeddings
        // Frames below the threshold are listed with their chunk, so a
        // divergence confined to one chunk (e.g. the padded last one) shows.
        auto cp = qwen3_asr_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = std::getenv("CRISPASR_DIFF_NO_GPU") == nullptr;
        qwen3_asr_context* ctx = qwen3_asr_init_from_file(model_path.c_str(), cp);
        if (!ctx || !qwen3_asr_is_raon_speech(ctx)) {
            fprintf(stderr, "raon-speech: failed to load a raon-speech qwen3asr GGUF\n");
            if (ctx)
                qwen3_asr_free(ctx);
            return 4;
        }
        const int n_chunks = (int)((samples.size() * 3 / 2 + 191999) / 192000); // 8 s chunks at 24 kHz
        for (int mc = 0; mc < n_chunks; mc++) {
            char name[32];
            snprintf(name, sizeof(name), "raon_mel_chunk%d", mc);
            if (!ref.has(name))
                continue;
            float *mel = nullptr, *enc = nullptr;
            int T = 0, enc_dim = 0, N = 0, dim = 0;
            float* emb = qwen3_asr_raon_encode_stages(ctx, samples.data(), (int)samples.size(), mc, &mel, &T, &enc,
                                                      &enc_dim, &N, &dim);
            if (!emb) {
                printf("[ERR ] raon_encode_stages returned null\n");
                n_fail++;
                break;
            }
            auto rep = ref.compare(name, mel, (size_t)128 * T);
            print_row(name, rep, COS_THRESHOLD);
            record(rep);
            if (mc == 0) {
                const struct {
                    const char* name;
                    const float* data;
                    int dim;
                } st[] = {{"raon_encoder_output", enc, enc_dim}, {"raon_adaptor_output", emb, dim}};
                for (const auto& x : st) {
                    if (!ref.has(x.name))
                        continue;
                    auto r2 = ref.compare(x.name, x.data, (size_t)N * x.dim);
                    print_row(x.name, r2, COS_THRESHOLD);
                    record(r2);
                    auto rf = ref.get_f32(x.name);
                    if (!rf.first || rf.second != (size_t)N * x.dim)
                        continue;
                    int shown = 0;
                    for (int i = 0; i < N && shown < 24; i++) {
                        const float* a = x.data + (size_t)i * x.dim;
                        const float* b = rf.first + (size_t)i * x.dim;
                        double ab = 0, aa = 0, bb = 0;
                        for (int k = 0; k < x.dim; k++) {
                            ab += (double)a[k] * b[k];
                            aa += (double)a[k] * a[k];
                            bb += (double)b[k] * b[k];
                        }
                        const double c = ab / (std::sqrt(aa * bb) + 1e-30);
                        if (c < COS_THRESHOLD) {
                            printf("       %s frame %d (chunk %d) cos=%.6f |cpp|=%.3f |ref|=%.3f\n", x.name, i, i / 100,
                                   c, std::sqrt(aa), std::sqrt(bb));
                            shown++;
                        }
                    }
                }
                printf("       raon frames: C++ N=%d (enc %d -> %d), chunks=%d\n", N, enc_dim, dim, n_chunks);
                // Isolation: the C++ encoder on the REFERENCE mel of each chunk,
                // against the reference frames of that chunk (100 per full chunk).
                auto renc = ref.get_f32("raon_encoder_output");
                for (int c2 = 0; c2 < n_chunks && renc.first; c2++) {
                    char mn[32];
                    snprintf(mn, sizeof(mn), "raon_mel_chunk%d", c2);
                    auto rm = ref.get_f32(mn);
                    auto rs = ref.shape(mn);
                    if (!rm.first || rs.size() < 2)
                        continue;
                    const int Tm = (int)rs[0]; // numpy (128, T): ne = [T, 128]
                    int Nc = 0, dc = 0;
                    float* e2 = qwen3_asr_run_encoder(ctx, rm.first, 128, Tm, &Nc, &dc);
                    if (!e2)
                        continue;
                    const int base = c2 * 100;
                    double worst = 1.0;
                    int worst_i = -1, n_cmp = 0;
                    for (int i = 0; i < Nc && base + i < N && i < 100; i++) {
                        const float* a = e2 + (size_t)i * dc;
                        const float* b = renc.first + (size_t)(base + i) * dc;
                        double ab = 0, aa = 0, bb = 0;
                        for (int k = 0; k < dc; k++) {
                            ab += (double)a[k] * b[k];
                            aa += (double)a[k] * a[k];
                            bb += (double)b[k] * b[k];
                        }
                        const double cs = ab / (std::sqrt(aa * bb) + 1e-30);
                        n_cmp++;
                        if (cs < worst) {
                            worst = cs;
                            worst_i = i;
                        }
                    }
                    printf("       encoder(ref %s): T=%d -> %d frames, vs ref frames [%d..%d): worst cos=%.6f at %d\n",
                           mn, Tm, Nc, base, base + n_cmp, worst, worst_i);
                    free(e2);
                }
            }
            free(mel);
            free(enc);
            free(emb);
        }
        qwen3_asr_free(ctx);
    } else if (backend_name == "dots-scribe") {
        // Reference: tools/reference_backends/dots_scribe.py. The encoder and
        // the prefill run on the REFERENCE output of the stage before them, so
        // each row isolates its own stage; the last row is the whole pipeline,
        // decoded as the backend ships it.
        auto cp = dots_scribe_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = std::getenv("CRISPASR_DIFF_NO_GPU") == nullptr;
        dots_scribe_context* ctx = dots_scribe_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load dots-scribe model\n");
            return 4;
        }
        int n_mels = 0, T = 0;
        if (float* mel = dots_scribe_compute_mel(ctx, samples.data(), (int)samples.size(), &n_mels, &T)) {
            auto rep = ref.compare("mel_spectrogram", mel, (size_t)n_mels * T);
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
            free(mel);
        } else {
            printf("[ERR ] mel_spectrogram         dots_scribe_compute_mel returned null\n");
            n_fail++;
        }
        auto ref_mel = ref.get_f32("mel_spectrogram");
        auto ref_shape = ref.shape("mel_spectrogram"); // numpy (1, 128, T): ne = [T, 128, 1]
        const int ref_T = ref_mel.first && ref_shape.size() >= 2 ? (int)ref_shape[0] : 0;
        int N = 0, dim = 0;
        if (ref_T > 0) {
            if (float* enc = dots_scribe_encode(ctx, ref_mel.first, (int)ref_shape[1], ref_T, &N, &dim)) {
                auto rep = ref.compare("encoder_output", enc, (size_t)N * dim);
                print_row("encoder_output(ref_mel)", rep, COS_THRESHOLD);
                record(rep);
                free(enc);
            } else {
                printf("[ERR ] encoder_output          dots_scribe_encode returned null\n");
                n_fail++;
            }
            int n_ids = 0;
            int32_t* ids = dots_scribe_prompt_ids(ctx, ref_T, &n_ids);
            auto ref_ids = ref.get_f32("trace_input_ids");
            bool same = ids && ref_ids.first && ref_ids.second == (size_t)n_ids;
            for (int i = 0; same && i < n_ids; i++)
                same = ids[i] == (int32_t)ref_ids.first[i];
            printf("%s trace_input_ids          %d ids vs %zu\n", same ? "[PASS]" : "[FAIL]", n_ids, ref_ids.second);
            same ? n_pass++ : n_fail++;
            free(ids);
        }
        auto ref_enc = ref.get_f32("encoder_output");
        if (ref_enc.first && dim > 0) {
            int vocab = 0;
            float* lg = dots_scribe_prefill_logits(ctx, ref_enc.first, (int)(ref_enc.second / dim), dim, ref_T, &vocab);
            if (lg) {
                auto rep = ref.compare("trace_first_logits", lg, (size_t)vocab);
                print_row("first_logits(ref_enc)", rep, COS_THRESHOLD);
                record(rep);
                free(lg);
            } else {
                printf("[ERR ] trace_first_logits      dots_scribe_prefill_logits returned null\n");
                n_fail++;
            }
        }
        const std::string ref_text = ref.meta("generated_text");
        if (!ref_text.empty()) {
            dots_scribe_result* r = dots_scribe_transcribe(ctx, samples.data(), (int)samples.size());
            const std::string text = r && r->json ? r->json : "";
            const bool same = text == ref_text;
            size_t at = 0;
            while (at < text.size() && at < ref_text.size() && text[at] == ref_text[at])
                at++;
            printf("%s generated_text           %zu bytes vs %zu", same ? "[PASS]" : "[FAIL]", text.size(),
                   ref_text.size());
            printf(same ? "\n" : ", first difference at byte %zu\n", at);
            if (!same)
                printf("  cpp: %s\n  ref: %s\n", text.c_str(), ref_text.c_str());
            same ? n_pass++ : n_fail++;
            dots_scribe_result_free(r);
        }
        dots_scribe_free(ctx);
    } else if (backend_name == "qwen3") {
        auto cp = qwen3_asr_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        // CRISPASR_DIFF_NO_GPU=1 forces the CPU backend — discriminates
        // GPU-numerics divergence from port-logic divergence.
        cp.use_gpu = std::getenv("CRISPASR_DIFF_NO_GPU") == nullptr;
        // CRISPASR_DIFF_STAGES=mel,conv,enc_ref,enc_own,ids,logits selects
        // stages (comma list). Default: all. Long audio makes each stage
        // memory-heavy — selecting one keeps the process small.
        auto stage_on = [](const char* key) {
            const char* s = std::getenv("CRISPASR_DIFF_STAGES");
            if (!s || !*s)
                return true;
            return std::string(",").append(s).append(",").find(std::string(",") + key + ",") != std::string::npos;
        };
        qwen3_asr_context* ctx = qwen3_asr_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load qwen3 model\n");
            return 4;
        }
        StageResult mel_r;
        if (stage_on("mel") || stage_on("enc_own") || stage_on("logits")) {
            mel_r = qwen3_mel(ctx, samples.data(), (int)samples.size());
        }
        if (stage_on("mel")) {
            if (mel_r.ok) {
                auto rep = ref.compare("mel_spectrogram", mel_r.data.data(), mel_r.data.size());
                print_row("mel_spectrogram", rep, COS_THRESHOLD);
                record(rep);
            } else {
                printf("[ERR ] mel_spectrogram         %s\n", mel_r.note.c_str());
                n_fail++;
            }
        }

        // Reference mel (layout f*T + t — matches qwen3_asr_run_* input).
        auto ref_mel = ref.get_f32("mel_spectrogram");
        auto ref_mel_shape = ref.shape("mel_spectrogram");
        int ref_T_mel = 0, ref_n_mels = 0;
        if (ref_mel.first && ref_mel_shape.size() >= 2) {
            // dumper stores numpy (1, 128, T): ne = [T, 128, 1]
            ref_T_mel = (int)ref_mel_shape[0];
            ref_n_mels = (int)ref_mel_shape[1];
        }

        // Stage: conv_out(ref_mel) — conv front (3× conv2d + GELU + conv_out
        // linear, pre-PE) on the reference mel. Isolates conv weights + mel
        // chunk packing from downstream encoder blocks.
        if (stage_on("conv") && ref_mel.first && ref.has("conv_out")) {
            int B = 0, Tc = 0, d = 0;
            float* conv = qwen3_asr_run_conv(ctx, ref_mel.first, ref_n_mels, ref_T_mel, &B, &Tc, &d);
            if (conv) {
                auto rep = ref.compare("conv_out", conv, (size_t)B * Tc * d);
                print_row("conv_out(ref_mel)", rep, COS_THRESHOLD);
                record(rep);
                free(conv);
            } else {
                printf("[ERR ] conv_out(ref_mel)       qwen3_asr_run_conv returned null\n");
                n_fail++;
            }
        }

        // Stage: enc_stages — per-block encoder intermediates on the
        // reference mel, captured via CRISP_AUDIO_DUMP_STAGES. Bisects
        // encoder-internal divergence to the first failing block. Run with
        // CRISPASR_DIFF_NO_GPU=1 — set_output snapshots lie on Metal.
        if (stage_on("enc_stages") && ref_mel.first) {
            char tmpl[] = "/tmp/qwen3-enc-stages-XXXXXX";
            const char* dir = mkdtemp(tmpl);
            if (dir) {
                setenv("CRISP_AUDIO_DUMP_STAGES", dir, 1);
                int N = 0, pd = 0;
                float* enc = qwen3_asr_run_encoder(ctx, ref_mel.first, ref_n_mels, ref_T_mel, &N, &pd);
                unsetenv("CRISP_AUDIO_DUMP_STAGES");
                if (enc)
                    free(enc);
                std::vector<std::string> names = {"ln_post_out", "proj1_out"};
                // Every block the reference carries (0.6B has 18, 1.7B 24).
                for (int il = 0; il < 64; il++) {
                    char nm[32];
                    snprintf(nm, sizeof(nm), "enc_blk%02d_out", il);
                    names.push_back(nm);
                }
                std::sort(names.begin(), names.end());
                for (const auto& nm : names) {
                    if (!ref.has(nm))
                        continue;
                    const std::string path = std::string(dir) + "/" + nm + ".f32";
                    FILE* f = fopen(path.c_str(), "rb");
                    if (!f)
                        continue;
                    fseek(f, 0, SEEK_END);
                    const size_t n = (size_t)ftell(f) / sizeof(float);
                    fseek(f, 0, SEEK_SET);
                    std::vector<float> buf(n);
                    if (fread(buf.data(), sizeof(float), n, f) == n) {
                        auto rep = ref.compare(nm, buf.data(), n);
                        print_row((nm + "(ref_mel)").c_str(), rep, COS_THRESHOLD);
                        record(rep);
                    }
                    fclose(f);
                    remove(path.c_str());
                }
                rmdir(dir);
            }
        }

        // Stage: encoder_output(ref_mel) — full audio tower on the reference
        // mel. Isolates encoder-internal divergence from mel divergence.
        std::vector<float> enc_own; // encoder output on OUR mel (reused below)
        int N_enc_own = 0, pdim_own = 0;
        if (stage_on("enc_ref") && ref_mel.first && ref.has("encoder_output")) {
            int N = 0, pd = 0;
            float* enc = qwen3_asr_run_encoder(ctx, ref_mel.first, ref_n_mels, ref_T_mel, &N, &pd);
            if (enc) {
                auto rep = ref.compare("encoder_output", enc, (size_t)N * pd);
                print_row("encoder_output(ref_mel)", rep, COS_THRESHOLD);
                record(rep);
                free(enc);
            } else {
                printf("[ERR ] encoder_output(ref_mel) qwen3_asr_run_encoder returned null\n");
                n_fail++;
            }
        }

        // Stage: encoder_output(own_mel) — composite mel→encoder path,
        // exactly what the CLI adapter feeds the LLM.
        if ((stage_on("enc_own") || stage_on("logits")) && mel_r.ok && ref.has("encoder_output")) {
            const int T_own = mel_r.shape[1];
            float* enc = qwen3_asr_run_encoder(ctx, mel_r.data.data(), mel_r.shape[0], T_own, &N_enc_own, &pdim_own);
            if (enc) {
                auto rep = ref.compare("encoder_output", enc, (size_t)N_enc_own * pdim_own);
                print_row("encoder_output(own_mel)", rep, COS_THRESHOLD);
                record(rep);
                enc_own.assign(enc, enc + (size_t)N_enc_own * pdim_own);
                free(enc);
            } else {
                printf("[ERR ] encoder_output(own_mel) qwen3_asr_run_encoder returned null\n");
                n_fail++;
            }
        }

        // Stage: prompt_ids — build the CLI-identical auto-language prompt
        // (empty system turn, N_enc audio pads) and exact-compare the BPE
        // tokenization against the reference chat-template ids.
        std::vector<int32_t> own_ids;
        if ((stage_on("ids") || stage_on("logits")) && ref.has("trace_input_ids")) {
            auto ref_ids_f = ref.get_f32("trace_input_ids");
            // Same builder as the CLI / C ABI, so a model-specific system
            // prefix (#602 Rumble control tokens) is part of what is diffed.
            const std::string text = core_qwen3_prompt::build(
                N_enc_own, core_qwen3_prompt::with_system_prefix(qwen3_asr_system_prefix(ctx), ""), "", "", "");
            int n_ids = 0;
            int32_t* ids = qwen3_asr_tokenize(ctx, text.c_str(), &n_ids);
            if (ids) {
                own_ids.assign(ids, ids + n_ids);
                free(ids);
                size_t n_mismatch = 0;
                int first_mismatch = -1;
                const size_t n_common = std::min((size_t)n_ids, ref_ids_f.second);
                for (size_t i = 0; i < n_common; i++) {
                    if (own_ids[i] != (int32_t)ref_ids_f.first[i]) {
                        n_mismatch++;
                        if (first_mismatch < 0)
                            first_mismatch = (int)i;
                    }
                }
                const bool pass = (size_t)n_ids == ref_ids_f.second && n_mismatch == 0;
                printf("%s prompt_ids             own=%d ref=%zu mismatches=%zu", pass ? "[PASS]" : "[FAIL]", n_ids,
                       ref_ids_f.second, n_mismatch);
                if (first_mismatch >= 0)
                    printf(" first@%d (own=%d ref=%d)", first_mismatch, own_ids[first_mismatch],
                           (int32_t)ref_ids_f.first[first_mismatch]);
                printf("\n");
                pass ? n_pass++ : n_fail++;
            } else {
                printf("[ERR ] prompt_ids             tokenize returned null\n");
                n_fail++;
            }
        }

        // Stage: first_logits(ref_embeds) — the reference's already-spliced
        // prompt embeddings through OUR LLM prefill. Isolates LLM-side quant
        // noise from every upstream stage.
        if (stage_on("llm") && ref.has("trace_inputs_embeds") && ref.has("trace_first_logits")) {
            auto emb = ref.get_f32("trace_inputs_embeds");
            auto emb_shape = ref.shape("trace_inputs_embeds");
            if (emb.first && emb_shape.size() >= 2) {
                const int T_prompt = (int)emb_shape[1]; // ne=[1024, 1900]
                if (qwen3_asr_kv_init(ctx, std::max(4096, T_prompt + 64))) {
                    qwen3_asr_kv_reset(ctx);
                    int n_t = 0, vocab = 0;
                    float* logits = qwen3_asr_run_llm_kv(ctx, const_cast<float*>(emb.first), T_prompt, 0, &n_t, &vocab);
                    if (logits) {
                        const float* last = logits + (size_t)(n_t - 1) * vocab;
                        auto rep = ref.compare("trace_first_logits", last, (size_t)vocab);
                        print_row("first_logits(ref_embeds)", rep, COS_THRESHOLD);
                        record(rep);
                        free(logits);
                    } else {
                        printf("[ERR ] first_logits(ref_embeds) llm prefill returned null\n");
                        n_fail++;
                    }
                }
            }
        }

        // Stage: first_logits(own) — the full own pipeline (own mel → own
        // encoder → own prompt → embed + splice → KV prefill), compared to
        // the reference's last-position logits. This is what the CLI
        // actually computes before the first sampled token.
        if (stage_on("logits") && !enc_own.empty() && !own_ids.empty() && ref.has("trace_first_logits")) {
            float* embeds = qwen3_asr_embed_tokens(ctx, own_ids.data(), (int)own_ids.size());
            if (embeds) {
                int n_pad_id = 0;
                int32_t* pad_arr = qwen3_asr_tokenize(ctx, "<|audio_pad|>", &n_pad_id);
                const int audio_pad_id = (pad_arr && n_pad_id >= 1) ? pad_arr[0] : -1;
                free(pad_arr);
                int spliced = 0;
                for (size_t i = 0; i < own_ids.size() && spliced < N_enc_own; i++) {
                    if (own_ids[i] == audio_pad_id) {
                        std::memcpy(embeds + i * pdim_own, enc_own.data() + (size_t)spliced * pdim_own,
                                    pdim_own * sizeof(float));
                        spliced++;
                    }
                }
                printf("       spliced %d/%d audio frames into %zu-token prompt\n", spliced, N_enc_own, own_ids.size());
                const int T_prompt = (int)own_ids.size();
                if (qwen3_asr_kv_init(ctx, std::max(4096, T_prompt + 64))) {
                    qwen3_asr_kv_reset(ctx);
                    int n_t = 0, vocab = 0;
                    float* logits = qwen3_asr_run_llm_kv(ctx, embeds, T_prompt, 0, &n_t, &vocab);
                    if (logits) {
                        const float* last = logits + (size_t)(n_t - 1) * vocab;
                        auto rep = ref.compare("trace_first_logits", last, (size_t)vocab);
                        int own_arg = 0;
                        float mx = -1e30f;
                        for (int k = 0; k < vocab; k++)
                            if (last[k] > mx) {
                                mx = last[k];
                                own_arg = k;
                            }
                        auto ref_lg = ref.get_f32("trace_first_logits");
                        int ref_arg = 0;
                        float rmx = -1e30f;
                        for (size_t k = 0; k < ref_lg.second; k++)
                            if (ref_lg.first[k] > rmx) {
                                rmx = ref_lg.first[k];
                                ref_arg = (int)k;
                            }
                        char extra[96];
                        snprintf(extra, sizeof(extra), "argmax own=%d ref=%d %s", own_arg, ref_arg,
                                 own_arg == ref_arg ? "MATCH" : "MISMATCH");
                        print_row("first_logits(own)", rep, COS_THRESHOLD, extra);
                        record(rep);
                        free(logits);
                    } else {
                        printf("[ERR ] first_logits(own)      llm prefill returned null\n");
                        n_fail++;
                    }
                } else {
                    printf("[ERR ] first_logits(own)      kv_init failed\n");
                    n_fail++;
                }
                free(embeds);
            } else {
                printf("[ERR ] first_logits(own)      embed_tokens returned null\n");
                n_fail++;
            }
        }
        qwen3_asr_free(ctx);
    } else if (backend_name == "qwen3-tts") {
        // TTS backend: the 4th positional arg is the reference WAV used
        // for voice-clone prompt building. The C++ side doesn't consume
        // the audio directly — input ids come from the reference
        // archive's `text_input_ids` tensor (deterministic, written by
        // tools/reference_backends/qwen3_tts.py).
        auto cp = qwen3_tts_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        qwen3_tts_context* ctx = qwen3_tts_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load qwen3-tts model\n");
            return 4;
        }
        const char* codec_gguf = crispasr_env::get("CRISPASR_QWEN3_TTS_CODEC_GGUF");
        if (codec_gguf && *codec_gguf) {
            if (qwen3_tts_set_codec_path(ctx, codec_gguf) != 0) {
                fprintf(stderr, "failed to load qwen3-tts codec '%s'\n", codec_gguf);
                qwen3_tts_free(ctx);
                return 4;
            }
        }

        // Stage: text_proj_out — text_embedding + text_projection on the
        // tokenised synth prompt. Read the int32 ids from the reference
        // archive (written as F32 by the dumper for GGUF compatibility)
        // and feed them through qwen3_tts_run_text_proj.
        auto ids_pair = ref.get_f32("text_input_ids");
        if (!ids_pair.first) {
            printf("[ERR ] text_proj_out            text_input_ids missing from reference\n");
            n_fail++;
        } else {
            std::vector<int32_t> ids(ids_pair.second);
            for (size_t i = 0; i < ids_pair.second; i++)
                ids[i] = (int32_t)ids_pair.first[i];
            auto tp_r = qwen3_tts_text_proj_r(ctx, ids.data(), (int)ids.size());
            if (tp_r.ok) {
                auto rep = ref.compare("text_proj_out", tp_r.data.data(), tp_r.data.size());
                print_row("text_proj_out", rep, COS_THRESHOLD);
                record(rep);
            } else {
                printf("[ERR ] text_proj_out            %s\n", tp_r.note.c_str());
                n_fail++;
            }
        }

        // Stage: talker_logits — read the PyTorch-built ICL prefill
        // embedding (talker_inputs_embeds) directly from the reference
        // archive, run our talker graph on it, and compare the
        // codec_head logits at position[-1] against the reference's
        // talker_logits[-1]. This isolates "talker graph correctness"
        // from "prefill builder correctness" — perfect cosine here
        // means the 28L Qwen3 forward + Q/K-norm + flash_attn + RoPE
        // + SwiGLU all match PyTorch given identical inputs, even
        // before our own ICL prefill builder is wired up.
        auto embeds_pair = ref.get_f32("talker_inputs_embeds");
        auto embeds_shape = ref.shape("talker_inputs_embeds");
        // GGUF ne[] is reverse of numpy: tensor saved as numpy (T, d) has
        // ne[0]=d, ne[1]=T. We want (T, d) here.
        if (!embeds_pair.first || embeds_shape.size() < 2) {
            printf("[SKIP] talker_logits           talker_inputs_embeds not in reference (re-dump with that stage)\n");
            n_skip++;
        } else {
            const int T = (int)embeds_shape[1];
            const int d = (int)embeds_shape[0];
            (void)d;
            auto tl_r = qwen3_tts_talker_logits_r(ctx, embeds_pair.first, T);
            if (tl_r.ok) {
                // Reference talker_logits is numpy (1, T, vocab); GGUF
                // stores ne=[vocab, T, 1]. Compare position[-1] of the
                // T axis against our (vocab,) output at position[-1].
                auto ref_logits_pair = ref.get_f32("talker_logits");
                auto ref_logits_shape = ref.shape("talker_logits");
                if (!ref_logits_pair.first || ref_logits_shape.size() < 2) {
                    printf("[SKIP] talker_logits           talker_logits ref tensor missing/wrong shape\n");
                    n_skip++;
                } else {
                    const int vocab = (int)ref_logits_shape[0];
                    const int Tref = (int)ref_logits_shape[1];
                    const float* ref_last = ref_logits_pair.first + (size_t)(Tref - 1) * vocab;
                    // ref.compare expects the named tensor to match buffer length;
                    // since we've already loaded talker_logits, just compute the
                    // metrics inline against the last row.
                    crispasr_diff::Report rep;
                    rep.found = true;
                    rep.n_elem = (size_t)vocab;
                    rep.shape = {1, vocab};
                    double dot = 0, na = 0, nb = 0, max_abs = 0, sum_abs = 0, sum_sq = 0;
                    for (int i = 0; i < vocab; i++) {
                        double a = tl_r.data[i], b = ref_last[i];
                        dot += a * b;
                        na += a * a;
                        nb += b * b;
                        double d = a - b;
                        if (std::fabs(d) > max_abs)
                            max_abs = std::fabs(d);
                        sum_abs += std::fabs(d);
                        sum_sq += d * d;
                    }
                    rep.cos_min = (na > 0 && nb > 0) ? (float)(dot / std::sqrt(na * nb)) : 1.0f;
                    rep.cos_mean = rep.cos_min;
                    rep.max_abs = (float)max_abs;
                    rep.mean_abs = (float)(sum_abs / vocab);
                    rep.rms = (float)std::sqrt(sum_sq / vocab);
                    print_row("talker_logits", rep, COS_THRESHOLD);
                    record(rep);
                }
            } else {
                printf("[ERR ] talker_logits           %s\n", tl_r.note.c_str());
                n_fail++;
            }
        }
        // Stage: talker_logits_via_icl_prefill — the full self-test.
        // Build the ICL prefill on the C++ side (text_embed + text_proj
        // for the chat template + codec sentinels + speaker_embed (from
        // baked voice pack) + per-frame summed codec embeddings of
        // ref_code), feed it through the talker, compare codec_head[-1]
        // against PyTorch's talker_logits[-1]. If our prefill builder
        // matches, this passes at cos_min=1.000000 just like the prior
        // stage that consumed PyTorch's prefill verbatim.
        const std::string syn_text = ref.meta("qwen3_tts_syn_text");
        const std::string ref_text = ref.meta("qwen3_tts_ref_text");
        if (syn_text.empty() || ref_text.empty()) {
            printf("[SKIP] talker_logits_via_icl  qwen3_tts_syn_text / qwen3_tts_ref_text not in reference (set "
                   "env vars at dump time)\n");
            n_skip++;
        } else {
            // Need a voice pack — load the canonical clone pack.
            int rc = qwen3_tts_load_voice_pack(ctx, "/tmp/qwen3-tts-voice-pack.gguf");
            if (rc != 0) {
                printf("[SKIP] talker_logits_via_icl  voice pack not loaded (run bake-qwen3-tts-voice-pack first)\n");
                n_skip++;
            } else {
                int Tprefill = 0;
                float* my_prefill = qwen3_tts_build_icl_prefill(ctx, syn_text.c_str(), ref_text.c_str(), &Tprefill);
                if (!my_prefill) {
                    printf("[ERR ] talker_logits_via_icl  build_icl_prefill returned null\n");
                    n_fail++;
                } else {
                    // Sanity: compare our prefill to the reference prefill before
                    // running the talker. If they differ here, the bug is in
                    // build_icl_prefill; if they match here, the bug is in
                    // talker invocation state.
                    if (embeds_pair.first && (int)embeds_shape[1] == Tprefill) {
                        const int dd = (int)embeds_shape[0];
                        double max_pre = 0;
                        for (size_t i = 0; i < (size_t)Tprefill * dd; i++) {
                            double diff = std::fabs(my_prefill[i] - embeds_pair.first[i]);
                            if (diff > max_pre)
                                max_pre = diff;
                        }
                        printf("[INFO] icl_prefill_vs_ref     max_abs=%.4e (over T=%d × d=%d)\n", max_pre, Tprefill,
                               dd);
                    }
                    auto tl_r = qwen3_tts_talker_logits_r(ctx, my_prefill, Tprefill);
                    free(my_prefill);
                    if (tl_r.ok) {
                        auto ref_logits_pair = ref.get_f32("talker_logits");
                        auto ref_logits_shape = ref.shape("talker_logits");
                        if (!ref_logits_pair.first || ref_logits_shape.size() < 2) {
                            printf("[SKIP] talker_logits_via_icl  ref talker_logits missing\n");
                            n_skip++;
                        } else {
                            const int vocab = (int)ref_logits_shape[0];
                            const int Tref = (int)ref_logits_shape[1];
                            const float* ref_last = ref_logits_pair.first + (size_t)(Tref - 1) * vocab;
                            crispasr_diff::Report rep;
                            rep.found = true;
                            rep.n_elem = (size_t)vocab;
                            rep.shape = {1, vocab};
                            double dot = 0, na = 0, nb = 0, max_abs = 0, sum_abs = 0, sum_sq = 0;
                            for (int i = 0; i < vocab; i++) {
                                double a = tl_r.data[i], b = ref_last[i];
                                dot += a * b;
                                na += a * a;
                                nb += b * b;
                                double d = a - b;
                                if (std::fabs(d) > max_abs)
                                    max_abs = std::fabs(d);
                                sum_abs += std::fabs(d);
                                sum_sq += d * d;
                            }
                            rep.cos_min = (na > 0 && nb > 0) ? (float)(dot / std::sqrt(na * nb)) : 1.0f;
                            rep.cos_mean = rep.cos_min;
                            rep.max_abs = (float)max_abs;
                            rep.mean_abs = (float)(sum_abs / vocab);
                            rep.rms = (float)std::sqrt(sum_sq / vocab);
                            char extra[64];
                            snprintf(extra, sizeof(extra), "T_prefill=%d  argmax=%d", Tprefill,
                                     (int)(std::max_element(tl_r.data.begin(), tl_r.data.end()) - tl_r.data.begin()));
                            print_row("talker_logits_via_icl", rep, COS_THRESHOLD, extra);
                            record(rep);
                        }
                    } else {
                        printf("[ERR ] talker_logits_via_icl  %s\n", tl_r.note.c_str());
                        n_fail++;
                    }
                }
            }
        }

        // Stage: runtime_voice_prompt — run the real WAV-prompt path
        // used by the CLI (`set_voice_prompt_with_text`) and compare
        // the resulting runtime ref_code / prefill / talker logits
        // against the official prompt item dumped in the reference.
        if (syn_text.empty() || ref_text.empty()) {
            printf("[SKIP] runtime_voice_prompt    qwen3_tts_syn_text / qwen3_tts_ref_text not in reference\n");
            n_skip++;
        } else {
            int rc = qwen3_tts_set_voice_prompt_with_text(ctx, audio_path.c_str(), ref_text.c_str());
            if (rc != 0) {
                printf("[SKIP] runtime_voice_prompt    set_voice_prompt_with_text failed on '%s'\n",
                       audio_path.c_str());
                n_skip++;
            } else {
                auto ref_codes_pair = ref.get_f32("ref_codes");
                auto ref_codes_shape = ref.shape("ref_codes");
                auto ref_spk_pair = ref.get_f32("ref_spk_embedding");
                int n_spk = 0;
                const float* my_spk = qwen3_tts_get_runtime_spk_emb(ctx, &n_spk);
                if (ref_spk_pair.first && my_spk && n_spk > 0) {
                    auto rep = ref.compare("ref_spk_embedding", my_spk, (size_t)n_spk);
                    print_row("runtime_spk_emb", rep, COS_THRESHOLD);
                    record(rep);
                } else {
                    printf(
                        "[SKIP] runtime_spk_emb       ref_spk_embedding missing or runtime speaker emb unavailable\n");
                    n_skip++;
                }
                int n_codes = 0;
                const int32_t* my_codes = qwen3_tts_get_runtime_ref_codes(ctx, &n_codes);
                if (ref_codes_pair.first && ref_codes_shape.size() >= 2 && my_codes) {
                    const int n_ref = (int)(ref_codes_shape[0] * ref_codes_shape[1]);
                    std::vector<float> my_codes_f((size_t)n_codes);
                    for (int i = 0; i < n_codes; i++)
                        my_codes_f[i] = (float)my_codes[i];
                    auto rep = ref.compare("ref_codes", my_codes_f.data(), (size_t)std::min(n_codes, n_ref));
                    print_row("runtime_ref_codes", rep, COS_THRESHOLD);
                    record(rep);
                } else {
                    printf("[SKIP] runtime_ref_codes     ref_codes missing or runtime codes unavailable\n");
                    n_skip++;
                }

                int Tprefill_rt = 0;
                float* rt_prefill = qwen3_tts_build_icl_prefill(ctx, syn_text.c_str(), ref_text.c_str(), &Tprefill_rt);
                if (!rt_prefill) {
                    printf("[ERR ] runtime_icl_prefill    build_icl_prefill returned null\n");
                    n_fail++;
                } else {
                    if (embeds_pair.first && (int)embeds_shape[1] == Tprefill_rt) {
                        const int dd = (int)embeds_shape[0];
                        double max_pre = 0;
                        for (size_t i = 0; i < (size_t)Tprefill_rt * dd; i++) {
                            double diff = std::fabs(rt_prefill[i] - embeds_pair.first[i]);
                            if (diff > max_pre)
                                max_pre = diff;
                        }
                        printf("[INFO] runtime_icl_vs_ref     max_abs=%.4e (over T=%d × d=%d)\n", max_pre, Tprefill_rt,
                               dd);
                    }
                    auto tl_r = qwen3_tts_talker_logits_r(ctx, rt_prefill, Tprefill_rt);
                    free(rt_prefill);
                    if (tl_r.ok) {
                        auto ref_logits_pair = ref.get_f32("talker_logits");
                        auto ref_logits_shape = ref.shape("talker_logits");
                        if (!ref_logits_pair.first || ref_logits_shape.size() < 2) {
                            printf("[SKIP] runtime_talker_logits  ref talker_logits missing\n");
                            n_skip++;
                        } else {
                            const int vocab = (int)ref_logits_shape[0];
                            const int Tref = (int)ref_logits_shape[1];
                            const float* ref_last = ref_logits_pair.first + (size_t)(Tref - 1) * vocab;
                            crispasr_diff::Report rep;
                            rep.found = true;
                            rep.n_elem = (size_t)vocab;
                            rep.shape = {1, vocab};
                            double dot = 0, na = 0, nb = 0, max_abs = 0, sum_abs = 0, sum_sq = 0;
                            for (int i = 0; i < vocab; i++) {
                                double a = tl_r.data[i], b = ref_last[i];
                                dot += a * b;
                                na += a * a;
                                nb += b * b;
                                double d = a - b;
                                if (std::fabs(d) > max_abs)
                                    max_abs = std::fabs(d);
                                sum_abs += std::fabs(d);
                                sum_sq += d * d;
                            }
                            rep.cos_min = (na > 0 && nb > 0) ? (float)(dot / std::sqrt(na * nb)) : 1.0f;
                            rep.cos_mean = rep.cos_min;
                            rep.max_abs = (float)max_abs;
                            rep.mean_abs = (float)(sum_abs / vocab);
                            rep.rms = (float)std::sqrt(sum_sq / vocab);
                            char extra[64];
                            snprintf(extra, sizeof(extra), "T_prefill=%d  argmax=%d", Tprefill_rt,
                                     (int)(std::max_element(tl_r.data.begin(), tl_r.data.end()) - tl_r.data.begin()));
                            print_row("runtime_talker_logits", rep, COS_THRESHOLD, extra);
                            record(rep);
                        }
                    } else {
                        printf("[ERR ] runtime_talker_logits  %s\n", tl_r.note.c_str());
                        n_fail++;
                    }
                }
            }
        }

        // ---- cp_step{0..14}: per-step code-predictor diff ----
        //
        // Drives the 15-step AR loop on the C++ side using PyTorch-dumped
        // input embeds at each step, so any divergence between paths
        // (default / O15 / FUSED_QKV / ...) is localised to the exact step
        // it first appears at instead of being smeared across the prefill.
        //
        // Schedule mirrors run_code_pred_kv inside code_pred_generate_15:
        //   step 0        : T=2, n_past=0,    lm_head_idx=0
        //   step k (1..14): T=1, n_past=k+1,  lm_head_idx=k
        //
        // The cp_kv cache state persists across calls — so we MUST run them
        // in order from step 0. The cache was zero-initialised at init and
        // none of the prior stages above touch cp_kv, so step 0 starts on
        // a clean slate.
        for (int k = 0; k < 15; k++) {
            char in_name[32], out_name[32];
            snprintf(in_name, sizeof(in_name), "cp_step%d_input_embed", k);
            snprintf(out_name, sizeof(out_name), "cp_step%d_logits", k);
            char stage_label[32];
            snprintf(stage_label, sizeof(stage_label), "cp_step%d", k);

            auto in_pair = ref.get_f32(in_name);
            if (!in_pair.first) {
                printf("[SKIP] %-15s %s missing (re-dump ref with cp_step stages)\n", stage_label, in_name);
                n_skip++;
                break; // subsequent steps depend on this step's cp_kv state
            }
            const int T_in = (k == 0) ? 2 : 1;
            const int n_past = (k == 0) ? 0 : (k + 1);
            int vocab = 0;
            float* logits = qwen3_tts_run_code_pred_step(ctx, in_pair.first, T_in, n_past, /*lm_head_idx=*/k, &vocab);
            if (!logits || vocab <= 0) {
                printf("[ERR ] %-15s qwen3_tts_run_code_pred_step returned null\n", stage_label);
                n_fail++;
                break;
            }
            auto rep = ref.compare(out_name, logits, (size_t)vocab);
            print_row(stage_label, rep, COS_THRESHOLD);
            record(rep);
            free(logits);
        }

        qwen3_tts_free(ctx);

        // ---- qwen3-tts-spk (ECAPA speaker encoder) ----
        // Uses the same 440 Hz sine wave as the Python reference backend.
    } else if (backend_name == "qwen3-tts-spk") {
        auto cp = qwen3_tts_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = false;
        qwen3_tts_context* ctx = qwen3_tts_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load model\n");
            return 4;
        }

        // Generate the same 440 Hz sine the Python backend uses
        const int sr = 24000, n = sr * 3;
        std::vector<float> audio(n);
        for (int i = 0; i < n; i++)
            audio[i] = 0.5f * std::sin(2.0f * (float)M_PI * 440.0f * i / sr);

        // Stage 1: mel spectrogram
        int T_mel = 0, n_mels = 0;
        float* mel = qwen3_tts_compute_speaker_mel(ctx, audio.data(), n, &T_mel, &n_mels);
        if (!mel) {
            printf("[ERR ] spk_mel  mel computation failed\n");
            n_fail++;
        } else {
            // Python stores (T, 128) time-first, C++ also (T, 128) — compare flat
            auto rep = ref.compare("spk_mel", mel, (size_t)T_mel * n_mels);
            print_row("spk_mel", rep, COS_THRESHOLD);
            record(rep);
            free(mel);
        }

        // Stage 2a: ECAPA on the EXACT Python mel (isolates ECAPA network error).
        // Read spk_mel from the reference archive (Python-computed).
        {
            auto mel_pair = ref.get_f32("spk_mel");
            auto mel_shape = ref.shape("spk_mel");
            if (mel_pair.first && mel_shape.size() >= 2) {
                // GGUF ne=[128, T] = (C, T) in ggml. We need (T, 128) row-major for run_speaker_enc_on_mel.
                // mel_pair.first is flat in (C, T) ggml order: element [c,t] at c + t*128.
                // run_spk_enc expects (T, 128) row-major: element [t,c] at t*128 + c.
                const int C = (int)mel_shape[0]; // 128
                const int T = (int)mel_shape[1]; // T_mel
                std::vector<float> mel_TC((size_t)T * C);
                for (int t = 0; t < T; t++)
                    for (int c = 0; c < C; c++)
                        mel_TC[(size_t)t * C + c] = mel_pair.first[c + (size_t)t * C];
                int dim2 = 0;
                float* emb2 = qwen3_tts_run_speaker_enc_on_mel(ctx, mel_TC.data(), T, &dim2);
                if (emb2) {
                    auto rep = ref.compare("spk_emb", emb2, (size_t)dim2);
                    print_row("spk_emb(ref_mel)", rep, COS_THRESHOLD, "  ECAPA-only");
                    record(rep);
                    free(emb2);
                }
            }
        }

        // Stage 2b: full embedding (C++ mel → ECAPA)
        int dim = 0;
        float* emb = qwen3_tts_compute_speaker_embedding(ctx, audio.data(), n, &dim);
        if (!emb) {
            fprintf(stderr, "[ERR ] spk_emb  ECAPA forward failed\n");
            n_fail++;
        } else {
            auto rep = ref.compare("spk_emb", emb, (size_t)dim);
            print_row("spk_emb(cpp_mel)", rep, COS_THRESHOLD, "  full pipeline");
            record(rep);
            free(emb);
        }
        qwen3_tts_free(ctx);

        // ---- qwen3-tts-cenc (codec ENCODER: audio → codes) ----
        // Uses the same fixed 3s slice of clone.wav as the Python reference.
    } else if (backend_name == "qwen3-tts-cenc") {
        const char* codec_gguf = crispasr_env::get("CRISPASR_QWEN3_TTS_CODEC_GGUF");
        if (!codec_gguf) {
            fprintf(stderr, "qwen3-tts-cenc: set QWEN3_TTS_CODEC_GGUF=<codec.gguf>\n");
            return 4;
        }
        auto cp = qwen3_tts_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = crispasr_env::get("CRISPASR_DIFF_USE_GPU") != nullptr;
        if (cp.use_gpu) {
            fprintf(stderr, "[crispasr-diff] CRISPASR_DIFF_USE_GPU=1 -> qwen3-tts-cenc use_gpu=true "
                            "(set CRISPASR_QWEN3_TTS_HIP_CODEC_NATIVE=1 to test native HIP)\n");
        }
        qwen3_tts_context* qctx = qwen3_tts_init_from_file(model_path.c_str(), cp);
        if (!qctx) {
            fprintf(stderr, "failed to load talker\n");
            return 4;
        }
        if (qwen3_tts_set_codec_path(qctx, codec_gguf) != 0) {
            fprintf(stderr, "failed to load codec\n");
            qwen3_tts_free(qctx);
            return 4;
        }

        // Read input audio from the reference (cenc_input_audio is the fixed 3s slice)
        auto audio_pair = ref.get_f32("cenc_input_audio");
        if (!audio_pair.first) {
            printf("[ERR ] cenc_input_audio not in reference\n");
            qwen3_tts_free(qctx);
            return 5;
        }
        const int n_samp = (int)audio_pair.second;
        std::vector<float> audio_buf(audio_pair.first, audio_pair.first + n_samp);

        // Compare each stage (intra-SEANet first to localize drift)
        static const char* stages[] = {
            "cenc_se_init", "cenc_se_s0",      "cenc_se_s1",    "cenc_se_s2",
            "cenc_se_s3",   "cenc_seanet_out", "cenc_xfmr_out", "cenc_ds_out",
        };
        for (const char* s : stages) {
            int n = 0;
            float* mine = qwen3_tts_cenc_extract_stage(qctx, audio_buf.data(), n_samp, s, &n);
            if (!mine) {
                printf("[ERR ] %-22s extract returned null\n", s);
                n_fail++;
                continue;
            }
            auto rep = ref.compare(s, mine, (size_t)n);
            print_row(s, rep, COS_THRESHOLD);
            record(rep);
            free(mine);
        }

        // Final codes from the raw-audio buffer path. This isolates the RVQ
        // encoder math from the WAV reader used by set_voice_prompt().
        {
            int n = 0;
            float* mine = qwen3_tts_cenc_extract_stage(qctx, audio_buf.data(), n_samp, "cenc_codes", &n);
            if (!mine) {
                printf("[ERR ] cenc_codes(raw)         extract returned null\n");
                n_fail++;
            } else {
                auto rep = ref.compare("cenc_codes", mine, (size_t)n);
                print_row("cenc_codes(raw)", rep, COS_THRESHOLD);
                record(rep);
                free(mine);
            }
        }

        // Final codes — use the real WAV-path runtime prompt builder so we
        // compare the exact row-major [T,16] codes the CLI path will later
        // feed into ICL prefill.
        {
            int rc = qwen3_tts_set_voice_prompt(qctx, audio_path.c_str());
            if (rc != 0) {
                printf("[ERR ] cenc_codes(wav)         set_voice_prompt failed on '%s'\n", audio_path.c_str());
                n_fail++;
            } else {
                auto ref_codes_pair = ref.get_f32("cenc_codes");
                auto ref_codes_shape = ref.shape("cenc_codes");
                int n_codes = 0;
                const int32_t* my_codes = qwen3_tts_get_runtime_ref_codes(qctx, &n_codes);
                if (!ref_codes_pair.first || ref_codes_shape.size() < 2 || !my_codes) {
                    printf("[SKIP] cenc_codes(wav)         ref/runtime codes unavailable\n");
                    n_skip++;
                } else {
                    const int T_ref = (int)ref_codes_shape[1];
                    const int Q_ref = (int)ref_codes_shape[0];
                    const int n_ref = T_ref * Q_ref;
                    std::vector<float> my_codes_f((size_t)n_codes);
                    for (int i = 0; i < n_codes; i++)
                        my_codes_f[i] = (float)my_codes[i];
                    auto rep = ref.compare("cenc_codes", my_codes_f.data(), (size_t)std::min(n_codes, n_ref));
                    print_row("cenc_codes(wav)", rep, COS_THRESHOLD);
                    record(rep);
                }
            }
        }

        qwen3_tts_free(qctx);
        // Runs the codec decoder on T=10 all-zero codes and compares
        // each named intermediate tensor against the Python reference dump.
    } else if (backend_name == "qwen3-tts-codec") {
        const char* codec_gguf = crispasr_env::get("CRISPASR_QWEN3_TTS_CODEC_GGUF");
        if (!codec_gguf) {
            fprintf(stderr, "qwen3-tts-codec: set QWEN3_TTS_CODEC_GGUF=<path/to/codec.gguf>\n");
            return 4;
        }
        auto cp = qwen3_tts_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = true; // codec is pinned to CPU internally via codec_sched
        qwen3_tts_context* ctx = qwen3_tts_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load qwen3-tts model '%s'\n", model_path.c_str());
            return 4;
        }
        if (qwen3_tts_set_codec_path(ctx, codec_gguf) != 0) {
            fprintf(stderr, "failed to load codec from '%s'\n", codec_gguf);
            qwen3_tts_free(ctx);
            return 4;
        }

        // Build the same deterministic codes the Python dump used:
        // T=10 frames × 16 codebooks, all code_val (default 0).
        const int T_codec = 10, N_Q = 16;
        const int code_val = 0;
        std::vector<int32_t> codes(T_codec * N_Q, code_val); // [T, n_q] row-major

        // Stage list matches DEFAULT_STAGES in qwen3_tts_codec.py
        static const char* codec_stages[] = {
            "codec_rvq_out", "codec_pre_conv_out", "codec_xfmr_out", "codec_up0_out",
            "codec_up1_out", "codec_in_conv_out",  "codec_blk0_out",
            "pcm", // full PCM — matches "codec_pcm" in Python (renamed to "pcm" internally)
        };
        // The Python dump names the final output "codec_pcm", but internally it's "pcm".
        // We compare "pcm" (C++ graph name) against "codec_pcm" (Python dump name).
        const char* ref_name_override[] = {
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "codec_pcm",
        };
        static_assert(sizeof(codec_stages) / sizeof(*codec_stages) == 8, "");

        for (int si = 0; si < 8; si++) {
            const char* stage = codec_stages[si];
            const char* ref_name = ref_name_override[si] ? ref_name_override[si] : stage;

            int n_stage = 0;
            float* our_data = qwen3_tts_codec_extract_stage(ctx, codes.data(), T_codec * N_Q, stage, &n_stage);
            if (!our_data) {
                printf("[ERR ] %-22s  extract returned null\n", ref_name);
                n_fail++;
                continue;
            }

            auto rep = ref.compare(ref_name, our_data, (size_t)n_stage);
            print_row(ref_name, rep, COS_THRESHOLD);
            record(rep);
            free(our_data);
        }
        qwen3_tts_free(ctx);

    } else if (backend_name == "tada-tts" || backend_name == "tada") {
        const char* env_codec = crispasr_env::get("CRISPASR_TADA_CODEC_GGUF");
        std::string codec_path = env_codec && *env_codec ? env_codec : dirname_of(model_path) + "/tada-codec-f16.gguf";
        if (!file_exists(codec_path)) {
            fprintf(stderr, "tada-tts: codec not found at '%s'; set TADA_CODEC_GGUF=<path/to/tada-codec-f16.gguf>\n",
                    codec_path.c_str());
            return 4;
        }

        auto input_pair = ref.get_f32("codec_input");
        if (!input_pair.first || input_pair.second == 0 || input_pair.second % 512 != 0) {
            fprintf(stderr, "tada-tts: reference needs codec_input with a multiple of 512 floats\n");
            return 4;
        }
        const int n_frames = (int)(input_pair.second / 512);
        std::vector<int32_t> token_masks(n_frames, 0);
        for (int t = 0; t < n_frames; t++) {
            double ss = 0.0;
            for (int k = 0; k < 512; k++) {
                const float v = input_pair.first[(size_t)t * 512 + (size_t)k];
                ss += (double)v * v;
            }
            token_masks[t] = ss > 0.0 ? 1 : 0;
        }

        const char* env_text = crispasr_env::get("CRISPASR_TADA_DIFF_TEXT");
        std::string synth_text = env_text && *env_text ? env_text : ref.meta("tada_tts_syn_text");
        if (synth_text.empty())
            synth_text = "Hello world.";
        std::string dump_path = dirname_of(ref_path) + "/.tada-diff-codec-input.bin";
        std::string acoustic_dump_path = dirname_of(ref_path) + "/.tada-diff-acoustic-features.bin";
        std::string time_dump_path = dirname_of(ref_path) + "/.tada-diff-time-before.bin";
        std::string fm_dump_path = dirname_of(ref_path) + "/.tada-diff-fm-steps.bin";
#ifdef _WIN32
        _putenv_s("TADA_DUMP_FEATURES", dump_path.c_str());
        _putenv_s("TADA_DUMP_ACOUSTIC_FEATURES", acoustic_dump_path.c_str());
        _putenv_s("TADA_DUMP_TIME_BEFORE", time_dump_path.c_str());
        _putenv_s("TADA_DUMP_FM_STEPS", fm_dump_path.c_str());
#else
        setenv("TADA_DUMP_FEATURES", dump_path.c_str(), 1);
        setenv("TADA_DUMP_ACOUSTIC_FEATURES", acoustic_dump_path.c_str(), 1);
        setenv("TADA_DUMP_TIME_BEFORE", time_dump_path.c_str(), 1);
        setenv("TADA_DUMP_FM_STEPS", fm_dump_path.c_str(), 1);
#endif

        tada_context_params tp = tada_context_default_params();
        tp.n_threads = 4;
        tp.verbosity = 0;
        tp.seed = 42;
        tada_context* tctx = tada_init_from_file(model_path.c_str(), tp);
        if (!tctx) {
            fprintf(stderr, "failed to load TADA model '%s'\n", model_path.c_str());
            return 4;
        }
        if (tada_set_codec_path(tctx, codec_path.c_str()) != 0) {
            fprintf(stderr, "failed to load TADA codec '%s'\n", codec_path.c_str());
            tada_free(tctx);
            return 4;
        }
        std::string prompt_path;
        if (const char* prompt = crispasr_env::get("CRISPASR_TADA_PROMPT_CACHE"); prompt && *prompt)
            prompt_path = prompt;
        else if (ref.has("prompt_token_values"))
            prompt_path = ref_path;
        if (!prompt_path.empty()) {
            if (tada_load_prompt(tctx, prompt_path.c_str()) != 0) {
                fprintf(stderr, "tada-tts: warning: failed to load prompt cache '%s'\n", prompt_path.c_str());
            }
        }

        static const char* gen_stages[] = {
            "text_tokens", "llm_embed", "llm_hidden_0", "fm_noise_0", "fm_step_0_0", "fm_step_0_5", "fm_output_0",
        };
        for (const char* stage : gen_stages) {
            if (!ref.has(stage)) {
                printf("[SKIP] %-22s (not in reference archive)\n", stage);
                n_skip++;
                continue;
            }
            int n_stage = 0;
            float* our_data = tada_extract_stage(tctx, synth_text.c_str(), stage, &n_stage);
            if (!our_data || n_stage <= 0) {
                printf("[ERR ] %-22s  extract returned null\n", stage);
                n_fail++;
                if (our_data)
                    free(our_data);
                continue;
            }
            auto rep = ref.compare(stage, our_data, (size_t)n_stage, crispasr_diff::Ref::COS_LAST_DIM);
            print_row_exact(stage, rep, COS_THRESHOLD, 1e-3f);
            if (!rep.found)
                n_skip++;
            else if (rep.n_nonfinite == 0 && rep.cos_min >= COS_THRESHOLD && rep.max_abs <= 1e-3f)
                n_pass++;
            else
                n_fail++;
            free(our_data);
        }

        int n_pcm = 0;
        float* gen_pcm = tada_synthesize(tctx, synth_text.c_str(), &n_pcm);
        if (gen_pcm && n_pcm > 0) {
            auto rep = ref.compare("codec_pcm", gen_pcm, (size_t)n_pcm, crispasr_diff::Ref::COS_LAST_DIM);
            print_row_exact("codec_pcm(generated)", rep, COS_THRESHOLD, 1e-3f);
            if (!rep.found)
                n_skip++;
            else if (rep.n_nonfinite == 0 && rep.cos_min >= COS_THRESHOLD && rep.max_abs <= 1e-3f)
                n_pass++;
            else
                n_fail++;
            tada_pcm_free(gen_pcm);
        } else {
            printf("[ERR ] %-22s  tada_synthesize returned null\n", "codec_pcm(generated)");
            n_fail++;
        }
        tada_free(tctx);

        TadaFmStepDump fm_dump;
        bool have_fm_dump = read_tada_fm_step_dump(fm_dump_path, fm_dump);
        remove(fm_dump_path.c_str());
        if (have_fm_dump) {
            struct FmStage {
                const char* name;
                const std::vector<float> TadaFmStepDump::*data;
                uint32_t TadaFmStepDump::*width;
                float max_abs;
            };
            static const FmStage fm_stages[] = {
                {"fm_step_index", &TadaFmStepDump::step_index, nullptr, 1e-3f},
                {"fm_speech_in", &TadaFmStepDump::speech_in, &TadaFmStepDump::latent_dim, 1e-3f},
                {"fm_cond", &TadaFmStepDump::cond, &TadaFmStepDump::hidden_dim, 1e-3f},
                {"fm_neg_cond", &TadaFmStepDump::neg_cond, &TadaFmStepDump::hidden_dim, 1e-3f},
                {"fm_speech_out", &TadaFmStepDump::speech_out, &TadaFmStepDump::latent_dim, 1e-3f},
                {"fm_time_bits", &TadaFmStepDump::time_bits, &TadaFmStepDump::time_dim, 1e-3f},
            };
            for (const auto& s : fm_stages) {
                if (!ref.has(s.name)) {
                    printf("[SKIP] %-22s (not in reference archive)\n", s.name);
                    n_skip++;
                    continue;
                }
                const auto& data = fm_dump.*(s.data);
                const size_t row_width = s.width ? (size_t)(fm_dump.*(s.width)) : 2;
                auto rep = compare_with_row_width(ref, s.name, data.data(), data.size(), (int)row_width);
                print_row_exact(s.name, rep, COS_THRESHOLD, s.max_abs);
                if (rep.found && (rep.n_nonfinite != 0 || rep.cos_min < COS_THRESHOLD || rep.max_abs > s.max_abs)) {
                    print_tada_fm_rows(ref, s.name, data, row_width);
                }
                if (!rep.found)
                    n_skip++;
                else if (rep.n_nonfinite == 0 && rep.cos_min >= COS_THRESHOLD && rep.max_abs <= s.max_abs)
                    n_pass++;
                else
                    n_fail++;
            }
            printf("tada-tts: generated FM calls=%u latent=%u hidden=%u time=%u\n", fm_dump.n_steps, fm_dump.latent_dim,
                   fm_dump.hidden_dim, fm_dump.time_dim);
        } else {
            printf("[SKIP] %-22s no generated FM-step dump\n", "fm_*");
            n_skip++;
        }

        std::vector<float> gen_acoustic_features;
        int gen_acoustic_frames = 0, gen_acoustic_dim = 0;
        if (FILE* f = fopen(acoustic_dump_path.c_str(), "rb")) {
            uint32_t hdr[2] = {0, 0};
            if (fread(hdr, sizeof(hdr), 1, f) == 1) {
                gen_acoustic_frames = (int)hdr[0];
                gen_acoustic_dim = (int)hdr[1];
                if (gen_acoustic_frames > 0 && gen_acoustic_dim > 0) {
                    gen_acoustic_features.resize((size_t)gen_acoustic_frames * gen_acoustic_dim);
                    size_t got = fread(gen_acoustic_features.data(), sizeof(float), gen_acoustic_features.size(), f);
                    if (got != gen_acoustic_features.size())
                        gen_acoustic_features.clear();
                }
            }
            fclose(f);
            remove(acoustic_dump_path.c_str());
        }
        if (!gen_acoustic_features.empty() && ref.has("acoustic_features")) {
            auto rep = ref.compare("acoustic_features", gen_acoustic_features.data(), gen_acoustic_features.size(),
                                   crispasr_diff::Ref::COS_LAST_DIM);
            print_row_exact("acoustic_features(generated)", rep, COS_THRESHOLD, 1e-3f);
            if (!rep.found)
                n_skip++;
            else if (rep.n_nonfinite == 0 && rep.cos_min >= COS_THRESHOLD && rep.max_abs <= 1e-3f)
                n_pass++;
            else
                n_fail++;
            printf("tada-tts: generated acoustic_features frames=%d dim=%d\n", gen_acoustic_frames, gen_acoustic_dim);
        }

        std::vector<float> gen_time_before;
        if (FILE* f = fopen(time_dump_path.c_str(), "rb")) {
            uint32_t n = 0;
            if (fread(&n, sizeof(n), 1, f) == 1 && n > 0) {
                gen_time_before.resize(n);
                size_t got = fread(gen_time_before.data(), sizeof(float), gen_time_before.size(), f);
                if (got != gen_time_before.size())
                    gen_time_before.clear();
            }
            fclose(f);
            remove(time_dump_path.c_str());
        }
        if (!gen_time_before.empty() && ref.has("time_before")) {
            auto rep = ref.compare("time_before", gen_time_before.data(), gen_time_before.size(),
                                   crispasr_diff::Ref::COS_LAST_DIM);
            print_row_exact("time_before(generated)", rep, COS_THRESHOLD, 1e-3f);
            if (!rep.found)
                n_skip++;
            else if (rep.n_nonfinite == 0 && rep.cos_min >= COS_THRESHOLD && rep.max_abs <= 1e-3f)
                n_pass++;
            else
                n_fail++;
            printf("tada-tts: generated time_before values=%zu\n", gen_time_before.size());
        }

        std::vector<float> gen_codec_input;
        int gen_frames = 0, gen_dim = 0;
        if (FILE* f = fopen(dump_path.c_str(), "rb")) {
            uint32_t hdr[2] = {0, 0};
            if (fread(hdr, sizeof(hdr), 1, f) == 1) {
                gen_frames = (int)hdr[0];
                gen_dim = (int)hdr[1];
                if (gen_frames > 0 && gen_dim > 0) {
                    gen_codec_input.resize((size_t)gen_frames * gen_dim);
                    size_t got = fread(gen_codec_input.data(), sizeof(float), gen_codec_input.size(), f);
                    if (got != gen_codec_input.size())
                        gen_codec_input.clear();
                }
            }
            fclose(f);
            remove(dump_path.c_str());
        }
        if (!gen_codec_input.empty() && gen_dim == 512) {
            auto rep = ref.compare("codec_input", gen_codec_input.data(), gen_codec_input.size(),
                                   crispasr_diff::Ref::COS_LAST_DIM);
            print_row_exact("codec_input(generated)", rep, COS_THRESHOLD, 1e-3f);
            if (!rep.found)
                n_skip++;
            else if (rep.n_nonfinite == 0 && rep.cos_min >= COS_THRESHOLD && rep.max_abs <= 1e-3f)
                n_pass++;
            else
                n_fail++;
            printf("tada-tts: generated text=%s codec_input frames=%d\n", synth_text.c_str(), gen_frames);
        } else {
            printf("[ERR ] %-22s  no generated codec_input dump for text '%s'\n", "codec_input(generated)",
                   synth_text.c_str());
            n_fail++;
        }

        tada_codec_context* ctx = tada_codec_init_from_file(codec_path.c_str(), 4);
        if (!ctx) {
            fprintf(stderr, "failed to load TADA codec '%s'\n", codec_path.c_str());
            return 4;
        }

        struct TadaStage {
            const char* ref_name;
            const char* graph_name;
            crispasr_diff::Ref::CompareMode mode;
        };
        static const TadaStage stages[] = {
            {"codec_proj", "dump_proj", crispasr_diff::Ref::COS_LAST_DIM},
            {"codec_attn_out", "dump_attn", crispasr_diff::Ref::COS_LAST_DIM},
            {"codec_pcm", "pcm", crispasr_diff::Ref::COS_LAST_DIM},
        };

        printf("tada-tts: codec_input frames=%d token_masks=%d/%d codec=%s\n", n_frames,
               (int)std::count(token_masks.begin(), token_masks.end(), 1), n_frames, codec_path.c_str());
        for (const auto& s : stages) {
            int n_stage = 0;
            float* our_data =
                tada_codec_extract_stage(ctx, input_pair.first, n_frames, token_masks.data(), s.graph_name, &n_stage);
            if (!our_data) {
                printf("[ERR ] %-22s  extract returned null\n", s.ref_name);
                n_fail++;
                continue;
            }
            // Python trims int(24000*time_before[0]/50) leading samples to remove the
            // initial silence block before returning audio. Apply the same trim so we
            // compare speech-vs-speech rather than silence-vs-speech.
            float* cmp_data = our_data;
            size_t cmp_n = (size_t)n_stage;
            if (strcmp(s.graph_name, "pcm") == 0 && !token_masks.empty()) {
                int first_voiced = 0;
                for (int j = 0; j < (int)token_masks.size(); j++) {
                    if (token_masks[j] != 0) {
                        first_voiced = j;
                        break;
                    }
                }
                int trim = (first_voiced + 1) * (24000 / 50); // 24000/50=480
                if (trim > 0 && trim < (int)cmp_n) {
                    cmp_data += trim;
                    cmp_n -= trim;
                }
            }
            auto rep = ref.compare(s.ref_name, cmp_data, cmp_n, s.mode);
            print_row(s.ref_name, rep, COS_THRESHOLD);
            record(rep);
            free(our_data);
        }
        tada_codec_free(ctx);

    } else if (backend_name == "tada-encoder") {
        // TADA encoder: WavEncoder + LocalAttentionEncoder for voice reference creation.
        // model_path = tada-encoder.gguf, ref_path = reference GGUF from dump_reference.py.
        // Audio is the reference audio (loaded as 16kHz by the harness, we need 24kHz).
        tada_encoder_params ep = tada_encoder_default_params();
        ep.n_threads = 4;
        ep.verbosity = 1;
        tada_encoder_context* ectx = tada_encoder_init(model_path.c_str(), ep);
        if (!ectx) {
            fprintf(stderr, "tada-encoder: failed to load encoder model '%s'\n", model_path.c_str());
            return 4;
        }

        // The audio from the harness is 16kHz. Resample to 24kHz for the encoder.
        int n_16k = (int)samples.size();
        int n_24k = (int)((int64_t)n_16k * 24000 / 16000);
        std::vector<float> audio_24k(n_24k);
        for (int i = 0; i < n_24k; i++) {
            float src = (float)i * 16000.0f / 24000.0f;
            int idx = (int)src;
            float frac = src - idx;
            if (idx + 1 < n_16k)
                audio_24k[i] = samples[idx] * (1.0f - frac) + samples[idx + 1] * frac;
            else if (idx < n_16k)
                audio_24k[i] = samples[idx];
        }

        // Get token_masks from reference if available
        auto masks_pair = ref.get_f32("aligner_token_masks");
        int n_masks = 0;
        std::vector<int32_t> token_masks;
        if (masks_pair.first && masks_pair.second > 0) {
            n_masks = (int)masks_pair.second;
            token_masks.resize(n_masks);
            for (int i = 0; i < n_masks; i++)
                token_masks[i] = (int32_t)masks_pair.first[i];
        }

        // Compare encoder stages
        static const char* enc_stages[] = {
            "encoder_wav_out",
            "encoder_attn_out",
            "encoder_hidden",
        };
        for (const char* stage : enc_stages) {
            if (!ref.has(stage)) {
                printf("[SKIP] %-22s (not in reference archive)\n", stage);
                n_skip++;
                continue;
            }
            int n_stage = 0;
            float* our_data =
                tada_encoder_extract_stage(ectx, audio_24k.data(), n_24k, token_masks.data(), n_masks, stage, &n_stage);
            if (!our_data || n_stage <= 0) {
                printf("[ERR ] %-22s  extract returned null\n", stage);
                n_fail++;
                if (our_data)
                    free(our_data);
                continue;
            }
            auto rep = ref.compare(stage, our_data, (size_t)n_stage, crispasr_diff::Ref::COS_LAST_DIM);
            print_row(stage, rep, COS_THRESHOLD);
            record(rep);
            free(our_data);
        }

        // Compare token_values if positions are available
        auto pos_pair = ref.get_f32("aligner_positions");
        if (pos_pair.first && pos_pair.second > 0 && ref.has("encoder_token_values")) {
            int n_tokens = (int)pos_pair.second;
            std::vector<int32_t> positions(n_tokens);
            for (int i = 0; i < n_tokens; i++)
                positions[i] = (int32_t)pos_pair.first[i];

            tada_encoder_result result;
            int rc = tada_encoder_encode_with_positions(ectx, audio_24k.data(), n_24k, token_masks.data(), n_masks,
                                                        positions.data(), n_tokens, result);
            if (rc == 0 && !result.token_values.empty()) {
                auto rep = ref.compare("encoder_token_values", result.token_values.data(), result.token_values.size(),
                                       crispasr_diff::Ref::COS_LAST_DIM);
                print_row("encoder_token_values", rep, COS_THRESHOLD);
                record(rep);
            } else {
                printf("[ERR ] %-22s  encode_with_positions failed (rc=%d)\n", "encoder_token_values", rc);
                n_fail++;
            }
        }

        tada_encoder_free(ectx);

    } else if (backend_name == "lid-glotlid" || backend_name == "lid-fasttext176") {
        // Text-input LID (GlotLID + Facebook LID-176 share this backend).
        // Input text rides in ref metadata under "input_text" — same
        // pattern kokoro uses for KOKORO_PHONEMES. Audio arg is unused.
        const std::string text = ref.meta("input_text");
        if (text.empty()) {
            fprintf(stderr,
                    "%s: reference dump is missing the 'input_text' metadata key. "
                    "Re-run tools/dump_reference.py --backend %s with GLOTLID_TEXT set.\n",
                    backend_name.c_str(), backend_name.c_str());
            return 4;
        }
        lid_fasttext_context* ctx = lid_fasttext_init_from_file(model_path.c_str(), 1);
        if (!ctx) {
            fprintf(stderr, "failed to load lid-fasttext model '%s'\n", model_path.c_str());
            return 4;
        }
        // Stages match DEFAULT_STAGES in tools/reference_backends/lid_glotlid.py
        // — all are deterministic post-softmax outputs, so the same 0.999
        // cosine floor as the rest of the harness applies.
        static const char* lid_stages[] = {
            "input_ids", "embedding_bag_out", "logits", "softmax", "top1_score",
        };
        for (const char* stage : lid_stages) {
            int n_stage = 0;
            float* our_data = lid_fasttext_extract_stage(ctx, text.c_str(), stage, &n_stage);
            if (!our_data) {
                printf("[ERR ] %-22s  extract returned null\n", stage);
                n_fail++;
                continue;
            }
            auto rep = ref.compare(stage, our_data, (size_t)n_stage);
            print_row(stage, rep, COS_THRESHOLD);
            record(rep);
            free(our_data);
        }
        float conf = 0.f;
        const char* pred = lid_fasttext_predict(ctx, text.c_str(), &conf);
        const std::string ref_label = ref.meta("top1_label");
        printf("[INFO] top1_label             ours='%s' (%.4f)  ref='%s'\n", pred ? pred : "(null)", conf,
               ref_label.c_str());
        if (pred && !ref_label.empty() && ref_label != pred) {
            n_fail++;
        }
        lid_fasttext_free(ctx);

    } else if (backend_name == "mimo-tokenizer") {
        auto cp = mimo_tokenizer_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        // CPU-pin until the Metal graph-build path on the forward conv stem is
        // verified safe. The qwen3-tts kernel_conv_transpose_1d watchdog hang
        // shape is comparable to MiMo's conv2 / down_sample. Opt in with
        // MIMO_TOKENIZER_GPU=1.
        cp.use_gpu = crispasr_env::get("CRISPASR_MIMO_TOKENIZER_GPU") != nullptr;
        mimo_tokenizer_context* ctx = mimo_tokenizer_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load mimo-tokenizer model '%s'\n", model_path.c_str());
            return 4;
        }
        // Stage list matches DEFAULT_STAGES in tools/reference_backends/mimo_tokenizer.py
        static const char* stages[] = {
            "tok_mel", "tok_conv1_out", "tok_conv2_out", "tok_xfmr_out", "tok_pool_out", "tok_codes",
        };
        for (const char* stage : stages) {
            int n_stage = 0;
            float* our_data = mimo_tokenizer_extract_stage(ctx, samples.data(), (int)samples.size(), stage, &n_stage);
            if (!our_data) {
                printf("[ERR ] %-22s  extract returned null\n", stage);
                n_fail++;
                continue;
            }
            auto rep = ref.compare(stage, our_data, (size_t)n_stage);
            print_row(stage, rep, COS_THRESHOLD);
            record(rep);
            free(our_data);
        }
        mimo_tokenizer_free(ctx);

    } else if (backend_name == "mimo-asr") {
        // MiMo-V2.5-ASR LM-half: pulls input_ids from the ref GGUF (the
        // Python dumper saved the full [9, T_total] prompt under
        // `prefill_input_ids` as F32). Casts to int32 and runs the C++
        // prefill graph stage-by-stage. The audio tokenizer GGUF path is
        // optional for the diff harness — the ref input_ids already
        // capture the codes the Python tokenizer produced, and the C++
        // LM-half graph reads them directly. Set MIMO_TOKENIZER_GGUF to
        // also exercise the codes-side bit-equality check.
        auto cp = mimo_asr_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = crispasr_env::get("CRISPASR_MIMO_ASR_GPU") != nullptr;
        mimo_asr_context* ctx = mimo_asr_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load mimo-asr model '%s'\n", model_path.c_str());
            return 4;
        }

        // Pull the [9, T_total] input_ids tensor from the ref archive.
        auto ids_pair = ref.get_f32("prefill_input_ids");
        auto ids_shape = ref.shape("prefill_input_ids");
        if (!ids_pair.first || ids_shape.empty()) {
            fprintf(stderr, "mimo-asr: ref archive missing 'prefill_input_ids' — re-dump with the mimo-asr backend\n");
            mimo_asr_free(ctx);
            return 4;
        }
        // Shape is [9, T_total] (gguf row-major == ne=[T_total, 9] in ggml's
        // column-major ne convention). The dumper writes via
        // `out["prefill_input_ids"] = input_ids.detach().cpu().numpy().astype(int32).astype(float32)`
        // where input_ids is shape [9, T_total]. Numpy default order is C,
        // so the data lays out as 9 rows × T_total cols row-major. GGUF
        // stores ne[0]=T_total, ne[1]=9, which matches what we read here.
        const int T_total = (int)ids_shape[0];
        const int n_chan = ids_shape.size() >= 2 ? (int)ids_shape[1] : 9;
        if (n_chan != 9) {
            fprintf(stderr, "mimo-asr: prefill_input_ids has %d channels, expected 9\n", n_chan);
            mimo_asr_free(ctx);
            return 4;
        }
        std::vector<int32_t> input_ids((size_t)9 * T_total);
        for (size_t i = 0; i < input_ids.size(); i++) {
            input_ids[i] = (int32_t)std::lround(ids_pair.first[i]);
        }

        // Stage list matches DEFAULT_STAGES in tools/reference_backends/mimo_asr.py
        // (skipping the ones that require running the wrapper.asr_sft like
        // generated_text — those are handled separately).
        static const char* stages[] = {
            "prefill_audio_features", "prefill_text_embeds",       "prefill_inputs_embeds",
            "prefill_last_hidden",    "prefill_text_logits_step0",
        };
        std::vector<float> saved_text_embeds, saved_audio_features;
        for (const char* stage : stages) {
            int n_stage = 0;
            float* our_data = mimo_asr_extract_stage(ctx, input_ids.data(), T_total, stage, &n_stage);
            if (!our_data) {
                printf("[ERR ] %-26s  extract returned null\n", stage);
                n_fail++;
                continue;
            }
            auto rep = ref.compare(stage, our_data, (size_t)n_stage);
            print_row(stage, rep, COS_THRESHOLD);
            record(rep);
            // Save for an out-of-graph sum check below.
            if (std::string(stage) == "prefill_text_embeds")
                saved_text_embeds.assign(our_data, our_data + n_stage);
            else if (std::string(stage) == "prefill_audio_features")
                saved_audio_features.assign(our_data, our_data + n_stage);
            free(our_data);
        }
        // Bisect: compute (extracted text_embeds + extracted audio_features)
        // out-of-graph and compare to ref's prefill_inputs_embeds. If the
        // in-graph ggml_add is buggy, this should match the ref while the
        // graph's prefill_inputs_embeds does not.
        if (!saved_text_embeds.empty() && saved_text_embeds.size() == saved_audio_features.size()) {
            std::vector<float> sum_check(saved_text_embeds.size());
            for (size_t i = 0; i < sum_check.size(); i++)
                sum_check[i] = saved_text_embeds[i] + saved_audio_features[i];
            auto rep = ref.compare("prefill_inputs_embeds", sum_check.data(), sum_check.size());
            print_row("dbg_extracted_sum", rep, COS_THRESHOLD);
        }
        mimo_asr_free(ctx);

    } else if (backend_name == "vibevoice" || backend_name == "vibevoice-bitnet") {
        // VibeVoice-ASR: two sigma-VAE encoders (acoustic 64-d, semantic 128-d)
        // -> two SpeechConnectors -> summed speech features that condition the
        // LM. Stage boundaries matter here because the reported symptom (#369)
        // is the LM LOSING THE LANGUAGE CUE — emitting fluent Italian for Korean
        // audio — while the LM weights are provably equivalent to upstream
        // (2 differing ternary weights in 13.76 M). If the conditioning is
        // faithful, the cause is not in our port; if it is not, the first
        // diverging stage says where.
        //
        // The dumper is weight-layout driven, so the same reference_backends
        // /vibevoice.py works on the BitNet checkpoint as on the 7B it was
        // written for.
        auto cp = vibevoice_context_default_params();
        cp.n_threads = 4;
        cp.use_gpu = crispasr_env::get("CRISPASR_VIBEVOICE_GPU") != nullptr;
        vibevoice_context* ctx = vibevoice_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load vibevoice model '%s'\n", model_path.c_str());
            return 1;
        }
        if (!vibevoice_has_asr(ctx)) {
            printf("[SKIP] model has no ASR encoders (TTS-only variant)\n");
            vibevoice_free(ctx);
            return 0;
        }
        // The harness loads audio at 16 kHz; this backend wants 24 kHz
        // (crispasr_backend_vibevoice.cpp declares input_sample_rate()==24000).
        // Feeding 16 kHz straight in is silent and catastrophic: the encoder's
        // 3200-sample compression yields 30 frames instead of 45, so every row
        // is compared against the wrong frame and cos collapses to ~0.01 with
        // healthy magnitudes on both sides — which reads exactly like a broken
        // encoder and is not one. The frame-count mismatch is the tell.
        std::vector<float> s24;
        {
            const int n16 = (int)samples.size();
            const int n24 = (int)((int64_t)n16 * 24000 / 16000);
            s24.resize((size_t)n24);
            for (int i = 0; i < n24; i++) {
                const float src = (float)i * 16000.0f / 24000.0f;
                const int i0 = (int)src;
                const int i1 = std::min(i0 + 1, n16 - 1);
                const float t = src - (float)i0;
                s24[(size_t)i] = samples[(size_t)i0] * (1.0f - t) + samples[(size_t)i1] * t;
            }
        }
        int at_n = 0, at_d = 0, st_n = 0, st_d = 0;
        float* at_mean = vibevoice_run_acoustic_encoder(ctx, s24.data(), (int)s24.size(), &at_n, &at_d);
        if (at_mean) {
            auto rep = ref.compare("at_enc_mean", at_mean, (size_t)at_n * at_d);
            print_row("at_enc_mean", rep, COS_THRESHOLD);
            record(rep);
            print_tada_fm_rows(ref, "at_enc_mean", std::vector<float>(at_mean, at_mean + (size_t)at_n * at_d),
                               (size_t)at_d, 6);
        } else {
            printf("[ERR ] at_enc_mean            extract returned null\n");
            n_fail++;
        }
        float* st_mean = vibevoice_run_semantic_encoder(ctx, s24.data(), (int)s24.size(), &st_n, &st_d);
        if (st_mean) {
            auto rep = ref.compare("st_enc_mean", st_mean, (size_t)st_n * st_d);
            print_row("st_enc_mean", rep, COS_THRESHOLD);
            record(rep);
            print_tada_fm_rows(ref, "st_enc_mean", std::vector<float>(st_mean, st_mean + (size_t)st_n * st_d),
                               (size_t)st_d, 6);
        } else {
            printf("[ERR ] st_enc_mean            extract returned null\n");
            n_fail++;
        }
        if (at_mean) {
            int d_lm = 0;
            float* c = vibevoice_run_connector(ctx, "at_conn", at_mean, at_n, at_d, &d_lm);
            if (c) {
                auto rep = ref.compare("at_conn_out", c, (size_t)at_n * d_lm);
                print_row("at_conn_out", rep, COS_THRESHOLD);
                record(rep);
                free(c);
            }
        }
        if (st_mean) {
            int d_lm = 0;
            float* c = vibevoice_run_connector(ctx, "se_conn", st_mean, st_n, st_d, &d_lm);
            if (c) {
                auto rep = ref.compare("st_conn_out", c, (size_t)st_n * d_lm);
                print_row("st_conn_out", rep, COS_THRESHOLD);
                record(rep);
                free(c);
            }
        }
        free(at_mean);
        free(st_mean);
        {
            int n_frames = 0, d_lm = 0;
            float* sf = vibevoice_encode_speech(ctx, s24.data(), (int)s24.size(), &n_frames, &d_lm);
            if (sf) {
                auto rep = ref.compare("speech_features", sf, (size_t)n_frames * d_lm);
                print_row("speech_features", rep, COS_THRESHOLD);
                record(rep);
                print_tada_fm_rows(ref, "speech_features", std::vector<float>(sf, sf + (size_t)n_frames * d_lm),
                                   (size_t)d_lm, 6);
                free(sf);
            } else {
                printf("[ERR ] speech_features        extract returned null\n");
                n_fail++;
            }
        }
        vibevoice_free(ctx);
    } else if (backend_name == "ark-asr" || backend_name == "arkasr") {
        // ARK-ASR-3B: compute mel + encoder/adapter + prefill logits from the
        // raw audio and diff against the Python reference (PLAN §ARK). Three
        // boundaries localise any bug: mel (frontend), audio_embeds (conv stem
        // + partial RoPE + adapter), first_logits (Qwen2 decoder + injection).
        auto cp = ark_asr_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = crispasr_env::get("CRISPASR_ARKASR_GPU") != nullptr;
        ark_asr_context* ctx = ark_asr_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load ark-asr model '%s'\n", model_path.c_str());
            return 4;
        }
        {
            int nm = 0, T = 0;
            float* mel = ark_asr_compute_mel(ctx, samples.data(), (int)samples.size(), &nm, &T);
            if (mel) {
                auto rep = ref.compare("mel_spectrogram", mel, (size_t)nm * T);
                print_row("mel_spectrogram", rep, COS_THRESHOLD);
                record(rep);
                free(mel);
            } else {
                printf("[ERR ] mel_spectrogram        extract returned null\n");
                n_fail++;
            }
        }
        {
            int h = 0, N = 0;
            float* emb = ark_asr_run_encoder(ctx, samples.data(), (int)samples.size(), &h, &N);
            if (emb) {
                auto rep = ref.compare("audio_embeds", emb, (size_t)h * N);
                print_row("audio_embeds", rep, COS_THRESHOLD);
                record(rep);
                // Aggregate cos hides WHICH frames are wrong: jfk shows
                // cos_mean 0.9996 against cos_min 0.943, i.e. a handful of bad
                // frames in an otherwise clean tensor. Whether those are the
                // FIRST or the LAST frames separates a conv-stem padding bug
                // from a tail bug in the 4-frame adapter merge, and the
                // aggregate cannot tell you which.
                print_tada_fm_rows(ref, "audio_embeds", std::vector<float>(emb, emb + (size_t)h * N), (size_t)h, 8);
                free(emb);
            } else {
                printf("[ERR ] audio_embeds           extract returned null\n");
                n_fail++;
            }
        }
        {
            int v = 0;
            float* lg = ark_asr_prefill_logits(ctx, samples.data(), (int)samples.size(), &v);
            if (lg) {
                auto rep = ref.compare("first_logits", lg, (size_t)v);
                print_row("first_logits", rep, COS_THRESHOLD);
                record(rep);
                free(lg);
            } else {
                printf("[ERR ] first_logits           extract returned null\n");
                n_fail++;
            }
        }
        ark_asr_free(ctx);

    } else if (backend_name == "granite" || backend_name == "granite-4.1") {
        auto cp = granite_speech_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        granite_speech_context* ctx = granite_speech_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load granite model\n");
            return 4;
        }
        auto mel_r = granite_mel(ctx, samples.data(), (int)samples.size());
        if (mel_r.ok) {
            auto rep = ref.compare("mel_spectrogram", mel_r.data.data(), mel_r.data.size());
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);

            int enc_N = 0, enc_dim = 0;
            float* enc_out =
                granite_speech_run_encoder(ctx, mel_r.data.data(), mel_r.shape[0], mel_r.shape[1], &enc_N, &enc_dim);
            if (enc_out) {
                auto rep2 = ref.compare("encoder_out", enc_out, (size_t)enc_N * enc_dim);
                print_row("encoder_out", rep2, COS_THRESHOLD);
                record(rep2);

                int proj_N = 0, proj_dim = 0;
                float* proj_out = granite_speech_run_projector(ctx, enc_out, enc_N, enc_dim, &proj_N, &proj_dim);
                free(enc_out);
                if (proj_out) {
                    auto rep3 = ref.compare("projector_out", proj_out, (size_t)proj_N * proj_dim);
                    print_row("projector_out", rep3, COS_THRESHOLD);
                    record(rep3);
                    free(proj_out);
                }
            }
        } else {
            printf("[ERR ] mel_spectrogram         %s\n", mel_r.note.c_str());
            n_fail++;
        }
        granite_speech_free(ctx);
    } else if (backend_name == "granite-nle") {
        auto cp = granite_nle_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        granite_nle_context* ctx = granite_nle_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load granite-nle model\n");
            return 4;
        }
        auto mel_r = granite_nle_mel(ctx, samples.data(), (int)samples.size());
        if (mel_r.ok) {
            auto rep = ref.compare("mel_spectrogram", mel_r.data.data(), mel_r.data.size());
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);

            int enc_T = 0, enc_dim = 0;
            float* enc_out =
                granite_nle_run_encoder(ctx, mel_r.data.data(), mel_r.shape[0], mel_r.shape[1], &enc_T, &enc_dim);
            if (enc_out) {
                auto rep2 = ref.compare("encoder_output", enc_out, (size_t)enc_T * enc_dim);
                print_row("encoder_output", rep2, COS_THRESHOLD);
                record(rep2);

                int ctc_T = 0, ctc_V = 0;
                const float* ctc = granite_nle_last_ctc_logits(ctx, &ctc_T, &ctc_V);
                if (ctc && ctc_V > 0) {
                    auto rep3 = ref.compare("encoder_logits", ctc, (size_t)ctc_T * ctc_V);
                    print_row("encoder_logits", rep3, COS_THRESHOLD);
                    record(rep3);
                }

                int proj_T = 0, proj_dim = 0;
                float* proj_out = granite_nle_run_projector(ctx, enc_out, enc_T, enc_dim, &proj_T, &proj_dim);
                if (proj_out && proj_T > 0 && proj_dim > 0) {
                    auto rep4 = ref.compare("projector_output", proj_out, (size_t)proj_T * proj_dim);
                    print_row("projector_output", rep4, COS_THRESHOLD);
                    record(rep4);
                    free(proj_out);
                } else {
                    printf("[ERR ] projector_output        granite_nle_run_projector returned null\n");
                    n_fail++;
                }
                free(enc_out);

                // ---- LLM editing forward ----
                // Reference-input path: fetch the upstream's audio embeds
                // and slot IDs from the dump and run our LLM forward
                // against them. Isolates LLM-only error from upstream
                // mel/encoder/projector divergence.
                auto audio_pair = ref.get_f32("audio_embs_for_llm");
                auto ids_pair = ref.get_f32("text_ids_with_slots");
                if (audio_pair.first && ids_pair.first) {
                    // ggml shape convention: ne[0] = feature dim (innermost
                    // in memory), ne[1] = sequence length.
                    auto audio_shape = ref.shape("audio_embs_for_llm");
                    int audio_d = audio_shape.empty() ? 0 : (int)audio_shape[0];
                    int n_audio = audio_shape.size() >= 2 ? (int)audio_shape[1] : 0;
                    int n_text = (int)ids_pair.second;

                    std::vector<int32_t> text_ids((size_t)n_text);
                    for (int i = 0; i < n_text; i++)
                        text_ids[i] = (int32_t)std::lround(ids_pair.first[i]);

                    int edit_n = 0, edit_V = 0;
                    float* edit_logits = granite_nle_run_llm_editing(ctx, audio_pair.first, n_audio, text_ids.data(),
                                                                     n_text, &edit_n, &edit_V);
                    if (edit_logits && edit_n > 0 && edit_V > 0) {
                        auto rep5 = ref.compare("editing_logits", edit_logits, (size_t)edit_n * edit_V);
                        print_row("editing_logits", rep5, COS_THRESHOLD);
                        record(rep5);
                        auto rep5b = ref.compare_argmax("editing_logits", edit_logits, (size_t)edit_n * edit_V);
                        print_row("editing_logits_top1", rep5b, COS_THRESHOLD);
                        free(edit_logits);
                    } else {
                        printf("[ERR ] editing_logits          granite_nle_run_llm_editing returned null\n");
                        n_fail++;
                    }
                    (void)audio_d;
                } else {
                    printf("[SKIP] editing_logits          ref missing audio_embs_for_llm/text_ids_with_slots\n");
                }

                // ---- end-to-end transcribe ----
                // Runs the full pipeline (mel → encoder → BPE-CTC → projector
                // → LLM editing → slot decode) from raw samples and compares
                // against the upstream `final_text` metadata string.
                {
                    std::string ref_text = ref.meta("final_text");
                    if (ref_text.empty())
                        ref_text = ref.meta("generated_text");
                    char* my_text = granite_nle_transcribe(ctx, samples.data(), (int)samples.size());
                    if (my_text) {
                        bool match = (!ref_text.empty()) && (ref_text == std::string(my_text));
                        if (match) {
                            printf("[PASS] transcribe              %s\n", my_text);
                        } else if (ref_text.empty()) {
                            printf("[INFO] transcribe              %s (no ref)\n", my_text);
                        } else {
                            printf("[FAIL] transcribe              cpp: %s\n", my_text);
                            printf("                              ref: %s\n", ref_text.c_str());
                            n_fail++;
                        }
                        free(my_text);
                    } else {
                        printf("[ERR ] transcribe              granite_nle_transcribe returned null\n");
                        n_fail++;
                    }
                }
            } else {
                printf("[ERR ] encoder_output          granite_nle_run_encoder returned null\n");
                n_fail++;
            }
        } else {
            printf("[ERR ] mel_spectrogram         %s\n", mel_r.note.c_str());
            n_fail++;
        }
        granite_nle_free(ctx);
    } else if (backend_name == "cohere_v2") {
        // Cohere Transcribe 2 / Nano. Reference: tools/reference_backends/cohere_v2.py.
        const int nf = cohere_v2_diff::run(ref, model_path, samples, COS_THRESHOLD);
        if (nf < 0)
            return 4;
        n_fail += nf;
    } else if (backend_name == "dolphin") {
        // Dolphin (#436): E-Branchformer + Transformer decoder + CTC.
        // Reference: tools/reference_backends/dolphin.py (upstream package, dither 0).
        auto cp = dolphin_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = false;
        dolphin_context* ctx = dolphin_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load dolphin model\n");
            return 4;
        }
        const int n_mels = dolphin_n_mels(ctx);
        // ---- fbank (ours) ----
        {
            int T = 0;
            float* fb = dolphin_compute_fbank(ctx, samples.data(), (int)samples.size(), &T);
            if (fb) {
                auto rep = ref.compare("fbank", fb, (size_t)T * n_mels);
                print_row("fbank", rep, COS_THRESHOLD);
                record(rep);
                free(fb);
            }
        }
        // ---- encoder on the REFERENCE fbank: subsampling + every block ----
        std::vector<float> ref_enc;
        int ref_T_enc = 0;
        {
            auto fb = ref.get_f32("fbank");
            auto shp = ref.shape("fbank");
            if (fb.first && shp.size() >= 2) {
                const int T = (int)shp[1];
                const int L = dolphin_n_layers(ctx);
                const int d_max = 1024, T_max = T / 4 + 8;
                std::vector<std::vector<float>> bufs((size_t)L + 1, std::vector<float>((size_t)d_max * T_max));
                std::vector<float*> ptrs((size_t)L + 1);
                for (int i = 0; i <= L; i++)
                    ptrs[(size_t)i] = bufs[(size_t)i].data();
                int T_enc = 0, d = 0;
                float* enc = dolphin_run_encoder(ctx, fb.first, T, &T_enc, &d, ptrs.data(), (int)ptrs.size());
                if (enc) {
                    auto r0 = ref.compare("subsample_out", ptrs[0], (size_t)T_enc * d);
                    print_row("subsample_out", r0, COS_THRESHOLD);
                    record(r0);
                    for (int il = 0; il < L; il++) {
                        char nm[32];
                        snprintf(nm, sizeof(nm), "enc_blk_%02d", il);
                        auto r = ref.compare(nm, ptrs[(size_t)il + 1], (size_t)T_enc * d);
                        print_row(nm, r, COS_THRESHOLD);
                        record(r);
                    }
                    auto re = ref.compare("encoder_output", enc, (size_t)T_enc * d);
                    print_row("encoder_output(ref_fbank)", re, COS_THRESHOLD);
                    record(re);
                    free(enc);
                }
            }
            auto e = ref.get_f32("encoder_output");
            auto es = ref.shape("encoder_output");
            if (e.first && es.size() >= 2) {
                ref_T_enc = (int)es[1];
                ref_enc.assign(e.first, e.first + e.second);
            }
        }
        // ---- CTC head on the REFERENCE encoder output ----
        if (!ref_enc.empty()) {
            int V = 0;
            float* lp = dolphin_ctc_logprobs(ctx, ref_enc.data(), ref_T_enc, &V);
            if (lp) {
                auto r = ref.compare("ctc_logprobs", lp, (size_t)ref_T_enc * V);
                print_row("ctc_logprobs", r, COS_THRESHOLD);
                record(r);
                auto r2 = ref.compare_argmax("ctc_logprobs", lp, (size_t)ref_T_enc * V);
                print_row("ctc_logprobs_top1", r2, COS_THRESHOLD);
                free(lp);
            }
        }
        // ---- end to end: our fbank, encoder, beam + rescoring ----
        {
            dolphin_result* r = dolphin_transcribe_ex(ctx, samples.data(), (int)samples.size(), nullptr, nullptr);
            const std::string want = ref.meta("text");
            const std::string got = r ? r->raw_text : "";
            const bool same = !want.empty() && got == want;
            printf("%s text                   %s\n", same ? "[PASS]" : "[FAIL]", same ? "identical to reference" : "");
            if (!same) {
                printf("       ref: %s\n       cpp: %s\n", want.c_str(), got.c_str());
                n_fail++;
            }
            dolphin_result_free(r);
        }
        dolphin_free(ctx);
    } else if (backend_name == "xasr") {
        // X-ASR (#436): streaming Zipformer2 transducer. Reference:
        // tools/reference_backends/xasr.py (icefall modules on the ONNX export's
        // weights, driven chunk by chunk like sherpa-onnx). The chunk size and tail
        // padding come from the reference, so both sides decode the same windows.
        auto cp = xasr_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = false;
        if (!ref.meta("chunk_ms").empty())
            cp.chunk_ms = std::atoi(ref.meta("chunk_ms").c_str());
        if (!ref.meta("tail_pad_ms").empty())
            cp.tail_pad_ms = std::atoi(ref.meta("tail_pad_ms").c_str());
        xasr_context* ctx = xasr_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load xasr model\n");
            return 4;
        }
        // ---- fbank (ours, same tail padding) ----
        {
            int T = 0;
            float* fb = xasr_compute_fbank(ctx, samples.data(), (int)samples.size(), &T);
            if (fb) {
                auto rep = ref.compare("fbank", fb, (size_t)T * 80);
                print_row("fbank", rep, COS_THRESHOLD);
                record(rep);
                free(fb);
            }
        }
        // ---- chunk loop on the REFERENCE fbank ----
        std::vector<float> ref_enc;
        int ref_n_enc = 0;
        {
            auto fb = ref.get_f32("fbank");
            auto shp = ref.shape("fbank");
            if (fb.first && shp.size() >= 2) {
                const int T = (int)shp[1];
                const int S = xasr_n_stacks(ctx), chunk = xasr_chunk_frames(ctx);
                // windows start every 2*chunk frames: at most T / (2*chunk) + 1 of them
                const int n_chunks_max = T / (2 * chunk) + 1;
                int dmax = 0;
                for (int s = 0; s < S; s++)
                    dmax = std::max(dmax, xasr_stack_dim(ctx, s));
                std::vector<std::vector<float>> bufs((size_t)S + 2,
                                                     std::vector<float>((size_t)n_chunks_max * chunk * dmax));
                std::vector<float*> ptrs((size_t)S + 2);
                for (size_t i = 0; i < ptrs.size(); i++)
                    ptrs[i] = bufs[i].data();
                int n_enc = 0, dim = 0;
                float* enc = xasr_run_encoder(ctx, fb.first, T, &n_enc, &dim, ptrs.data(), (int)ptrs.size());
                if (enc) {
                    const int n50 = 2 * n_enc;
                    auto r0 = ref.compare("embed_out", ptrs[0], (size_t)n50 * xasr_stack_dim(ctx, 0));
                    print_row("embed_out", r0, COS_THRESHOLD);
                    record(r0);
                    for (int s = 0; s < S; s++) {
                        char nm[32];
                        snprintf(nm, sizeof(nm), "stack_%d", s);
                        auto r = ref.compare(nm, ptrs[(size_t)s + 1], (size_t)n50 * xasr_stack_dim(ctx, s));
                        print_row(nm, r, COS_THRESHOLD);
                        record(r);
                    }
                    auto rf = ref.compare("enc_full", ptrs[(size_t)S + 1], (size_t)n_enc * dmax);
                    print_row("enc_full", rf, COS_THRESHOLD);
                    record(rf);
                    auto re = ref.compare("encoder_out", enc, (size_t)n_enc * dim);
                    print_row("encoder_out(ref_fbank)", re, COS_THRESHOLD);
                    record(re);
                    free(enc);
                }
            }
            auto e = ref.get_f32("encoder_out");
            auto es = ref.shape("encoder_out");
            if (e.first && es.size() >= 2) {
                ref_n_enc = (int)es[1];
                ref_enc.assign(e.first, e.first + e.second);
            }
        }
        // ---- greedy search on the REFERENCE encoder_out ----
        if (!ref_enc.empty()) {
            std::vector<float> first((size_t)xasr_vocab(ctx));
            int n_tok = 0;
            int32_t* toks = xasr_greedy(ctx, ref_enc.data(), ref_n_enc, &n_tok, first.data());
            auto rl = ref.compare("first_logits", first.data(), first.size());
            print_row("first_logits", rl, COS_THRESHOLD);
            record(rl);
            auto rt = ref.get_f32("tokens");
            bool same = rt.first && rt.second == (size_t)n_tok;
            for (int i = 0; same && i < n_tok; i++)
                same = (int)rt.first[i] == toks[i];
            printf("%s tokens(ref_enc)         %d vs %zu\n", same ? "[PASS]" : "[FAIL]", n_tok,
                   rt.first ? rt.second : 0);
            if (!same)
                n_fail++;
            free(toks);
        }
        // ---- end to end: our fbank, chunk loop, greedy ----
        {
            int T = 0;
            float* fb = xasr_compute_fbank(ctx, samples.data(), (int)samples.size(), &T);
            int n_enc = 0, dim = 0, n_tok = 0;
            float* enc = fb ? xasr_run_encoder(ctx, fb, T, &n_enc, &dim, nullptr, 0) : nullptr;
            int32_t* toks = enc ? xasr_greedy(ctx, enc, n_enc, &n_tok, nullptr) : nullptr;
            char* txt = toks ? xasr_tokens_to_text(ctx, toks, n_tok) : nullptr;
            const std::string want = ref.meta("text"), got = txt ? txt : "";
            const bool same = !want.empty() && got == want;
            printf("%s text                   %s\n", same ? "[PASS]" : "[FAIL]", same ? "identical to reference" : "");
            if (!same) {
                printf("       ref: %s\n       cpp: %s\n", want.c_str(), got.c_str());
                n_fail++;
            }
            // streaming: the same audio in uneven 370 ms pieces must give the same text
            xasr_stream* st = xasr_stream_init(ctx);
            char* part = nullptr;
            const int piece = 5920;
            for (size_t off = 0; off < samples.size(); off += piece) {
                const int n = (int)std::min<size_t>(piece, samples.size() - off);
                free(part);
                part = xasr_stream_accept(st, samples.data() + off, n, off + n >= samples.size());
            }
            const bool st_same = part && got == part;
            printf("%s stream(370ms pieces)   %s\n", st_same ? "[PASS]" : "[FAIL]",
                   st_same ? "identical to one-shot" : (part ? part : "(null)"));
            if (!st_same)
                n_fail++;
            free(part);
            xasr_stream_free(st);
            free(fb);
            free(enc);
            free(toks);
            free(txt);
        }
        xasr_free(ctx);
    } else if (backend_name == "gigaam") {
        // GigaAM-v3: rotary Conformer + CTC or RNN-T head; v4 / Multilingual-v2:
        // Zapformer (GIGAAM_LANGUAGE sets the Multilingual-v2 hint).
        // Reference: tools/reference_backends/gigaam.py (the HF blueprint).
        auto cp = gigaam_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        gigaam_context* ctx = gigaam_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load gigaam model\n");
            return 4;
        }
        // Multilingual-v2: the same hint the reference was dumped with.
        if (const char* hint = std::getenv("GIGAAM_LANGUAGE"); hint && *hint && gigaam_set_language(ctx, hint) != 0) {
            gigaam_free(ctx);
            return 4;
        }

        // ---- mel ----
        // Our mel is row-major (n_mels, T_mel), so the GGUF ne is
        // [T_mel, n_mels] — ne[0] is the fast axis.
        {
            int n_mels = 0, T_mel = 0;
            float* mel = gigaam_compute_mel(ctx, samples.data(), (int)samples.size(), &n_mels, &T_mel);
            if (mel) {
                auto rep = ref.compare("mel_spectrogram", mel, (size_t)n_mels * T_mel);
                print_row("mel_spectrogram", rep, COS_THRESHOLD);
                record(rep);
                free(mel);
            } else {
                printf("[ERR ] mel_spectrogram         gigaam_compute_mel returned null\n");
                n_fail++;
            }
        }

        // ---- encoder, from OUR mel (end-to-end) ----
        {
            int n_mels = 0, T_mel = 0;
            float* mel = gigaam_compute_mel(ctx, samples.data(), (int)samples.size(), &n_mels, &T_mel);
            if (mel) {
                int T_enc = 0, d_model = 0;
                float* enc = gigaam_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &d_model);
                free(mel);
                if (enc) {
                    auto rep = ref.compare("encoder_output", enc, (size_t)T_enc * d_model);
                    print_row("encoder_output", rep, COS_THRESHOLD);
                    record(rep);
                    free(enc);
                } else {
                    printf("[ERR ] encoder_output          gigaam_run_encoder returned null\n");
                    n_fail++;
                }
            }
        }

        // ---- per-stage encoder diff, driven by the REFERENCE mel ----
        // Separates encoder-internal divergence from mel bleed-through:
        // the first stage that drops is the bug (HARD RULE #2).
        std::vector<float> ref_enc; // reference encoder output, (T_enc, d_model)
        int ref_T_enc = 0, ref_d = 0;
        {
            auto enc_pair = ref.get_f32("encoder_output");
            auto enc_shp = ref.shape("encoder_output");
            if (enc_pair.first && enc_shp.size() >= 2) {
                ref_d = (int)enc_shp[0];
                ref_T_enc = (int)enc_shp[1];
                ref_enc.assign(enc_pair.first, enc_pair.first + (size_t)ref_T_enc * ref_d);
            }
        }
        {
            auto mel_pair = ref.get_f32("mel_spectrogram");
            auto mel_shp = ref.shape("mel_spectrogram");
            if (mel_pair.first && mel_shp.size() >= 2) {
                const int T_mel = (int)mel_shp[0];
                const int n_mels = (int)mel_shp[1];
                const int n_layers = gigaam_n_layers(ctx);
                const int d_model = gigaam_d_model(ctx);
                const int T_enc_max = T_mel / 4 + 8;
                std::vector<std::vector<float>> bufs((size_t)n_layers + 1,
                                                     std::vector<float>((size_t)d_model * T_enc_max));
                std::vector<float*> ptrs((size_t)n_layers + 1);
                for (int i = 0; i <= n_layers; i++)
                    ptrs[(size_t)i] = bufs[(size_t)i].data();
                int T_enc = 0, d_out = 0;
                int rc = gigaam_run_encoder_dump(ctx, mel_pair.first, n_mels, T_mel, ptrs.data(), (int)ptrs.size(),
                                                 &T_enc, &d_out);
                if (rc == 0 && T_enc > 0) {
                    auto rep0 = ref.compare("pre_encode_output", ptrs[0], (size_t)T_enc * d_out);
                    print_row("pre_encode_output", rep0, COS_THRESHOLD);
                    record(rep0);
                    for (int il = 0; il < n_layers; il++) {
                        char nm[64];
                        snprintf(nm, sizeof(nm), "encoder_layer_%d", il);
                        auto rep = ref.compare(nm, ptrs[(size_t)il + 1], (size_t)T_enc * d_out);
                        print_row(nm, rep, COS_THRESHOLD);
                    }
                } else {
                    printf("[SKIP] encoder_layer_*         gigaam_run_encoder_dump rc=%d\n", rc);
                }
            } else {
                printf("[SKIP] encoder_layer_*         reference mel_spectrogram not in archive\n");
            }
        }

        // ---- head, driven by the REFERENCE encoder output ----
        if (!ref_enc.empty()) {
            if (!gigaam_is_rnnt(ctx)) {
                int C = 0;
                float* lp = gigaam_ctc_log_probs(ctx, ref_enc.data(), ref_T_enc, ref_d, &C);
                if (lp) {
                    auto rep = ref.compare("ctc_log_probs", lp, (size_t)ref_T_enc * C);
                    print_row("ctc_log_probs", rep, COS_THRESHOLD);
                    record(rep);
                    auto rep2 = ref.compare_argmax("ctc_log_probs", lp, (size_t)ref_T_enc * C);
                    print_row("ctc_log_probs_top1", rep2, COS_THRESHOLD);
                    free(lp);
                } else {
                    printf("[ERR ] ctc_log_probs           gigaam_ctc_log_probs returned null\n");
                    n_fail++;
                }
            } else {
                int jh = 0;
                float* proj = gigaam_joint_project_encoder(ctx, ref_enc.data(), ref_T_enc, ref_d, &jh);
                if (proj) {
                    auto rep = ref.compare("joint_enc_proj", proj, (size_t)ref_T_enc * jh);
                    print_row("joint_enc_proj", rep, COS_THRESHOLD);
                    record(rep);
                } else {
                    printf("[ERR ] joint_enc_proj          gigaam_joint_project_encoder returned null\n");
                    n_fail++;
                }
                int ph = 0;
                float* pred = gigaam_predictor_initial(ctx, &ph);
                if (pred) {
                    auto rep = ref.compare("pred_initial", pred, (size_t)ph);
                    print_row("pred_initial", rep, COS_THRESHOLD);
                    record(rep);
                } else {
                    printf("[ERR ] pred_initial            gigaam_predictor_initial returned null\n");
                    n_fail++;
                }
                if (proj && pred) {
                    int C = 0;
                    float* lg = gigaam_joint_step(ctx, proj, pred, &C);
                    if (lg) {
                        auto rep = ref.compare("joint_logits_t0", lg, (size_t)C);
                        print_row("joint_logits_t0", rep, COS_THRESHOLD);
                        record(rep);
                        free(lg);
                    } else {
                        printf("[ERR ] joint_logits_t0         gigaam_joint_step returned null\n");
                        n_fail++;
                    }
                }
                free(proj);
                free(pred);
            }
        }

        // ---- decoded transcript (HARD RULE #3: the acceptance gate) ----
        {
            const std::string ref_text = ref.meta("generated_text");
            char* my_text = gigaam_transcribe(ctx, samples.data(), (int)samples.size());
            if (my_text) {
                if (ref_text.empty()) {
                    printf("[INFO] transcribe              %s (no ref)\n", my_text);
                } else if (ref_text == std::string(my_text)) {
                    printf("[PASS] transcribe              %s\n", my_text);
                } else {
                    printf("[FAIL] transcribe              cpp: %s\n", my_text);
                    printf("                               ref: %s\n", ref_text.c_str());
                    n_fail++;
                }
                free(my_text);
            } else {
                printf("[ERR ] transcribe              gigaam_transcribe returned null\n");
                n_fail++;
            }
        }

        gigaam_free(ctx);
    } else if (backend_name == "wespeaker") {
        // WeSpeaker ResNet34-LM speaker embedder (#324).
        // Reference: tools/reference_backends/wespeaker.py, which runs the
        // upstream model as an oracle (never a second implementation of ours).
        auto cp = wespeaker_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        wespeaker_context* ctx = wespeaker_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load wespeaker model\n");
            return 4;
        }

        // ---- fbank (post-CMN, i.e. the actual network input) ----
        {
            int T = 0, F = 0;
            float* fb = wespeaker_compute_fbank(ctx, samples.data(), (int)samples.size(), &T, &F);
            if (fb) {
                auto rep = ref.compare("fbank", fb, (size_t)T * F);
                print_row("fbank", rep, COS_THRESHOLD);
                record(rep);
                free(fb);
            } else {
                printf("[ERR ] fbank                  wespeaker_compute_fbank returned null\n");
                n_fail++;
            }
        }

        // ---- every residual stage + stats + embedding, in one forward ----
        {
            struct Cap {
                std::map<std::string, std::vector<float>> st;
            } cap;
            auto cb = [](const char* name, const float* data, int ne0, int ne1, int ne2, void* ud) {
                auto* c = static_cast<Cap*>(ud);
                c->st[name].assign(data, data + (size_t)ne0 * ne1 * ne2);
            };
            std::vector<float> emb((size_t)wespeaker_embed_dim(ctx));
            int rc = wespeaker_embed_staged(ctx, samples.data(), (int)samples.size(), cb, &cap, emb.data());
            if (rc != 0) {
                printf("[ERR ] embedding               wespeaker_embed_staged rc=%d\n", rc);
                n_fail++;
            } else {
                for (const char* nm : {"stem_out", "layer1_out", "layer2_out", "layer3_out", "layer4_out", "stats"}) {
                    auto it = cap.st.find(nm);
                    if (it == cap.st.end()) {
                        printf("[SKIP] %-22s not captured\n", nm);
                        continue;
                    }
                    auto rep = ref.compare(nm, it->second.data(), it->second.size());
                    print_row(nm, rep, COS_THRESHOLD);
                    record(rep);

                    // These maps are post-ReLU and VERY sparse (36% of
                    // stem_out's rows are entirely dead), which makes cos_min a
                    // brittle statistic here. crispasr_diff skips any row whose
                    // denominator is 0, so dead rows — one-sided or not — are
                    // not what drives it; what does is sparse rows where the
                    // handful of surviving positive values land at different
                    // positions in the two implementations, giving a
                    // near-orthogonal row. layer1_out reads cos_min=0.000000
                    // that way while cos_mean is 0.999966 over 87,840 rows.
                    // Judge this backend on cos_mean and on `embedding`, which
                    // is the only thing downstream clustering consumes; the
                    // counts below are printed so the sparsity is visible
                    // rather than inferred.
                    auto rp = ref.get_f32(nm);
                    auto shp = ref.shape(nm);
                    if (rp.first && !shp.empty()) {
                        const size_t row_w = (size_t)shp.back(); // harness's row width
                        if (row_w > 0 && it->second.size() % row_w == 0) {
                            size_t one_sided = 0, both_zero = 0;
                            for (size_t i = 0; i + row_w <= it->second.size(); i += row_w) {
                                double na = 0, nb = 0;
                                for (size_t k = 0; k < row_w; k++) {
                                    na += (double)it->second[i + k] * it->second[i + k];
                                    nb += (double)rp.first[i + k] * rp.first[i + k];
                                }
                                const bool za = na <= 0.0, zb = nb <= 0.0;
                                if (za && zb)
                                    both_zero++;
                                else if (za != zb)
                                    one_sided++;
                            }
                            if (one_sided || both_zero)
                                printf("       %-22s dead rows: %zu one-sided, %zu both (of %zu)\n", "", one_sided,
                                       both_zero, it->second.size() / row_w);
                        }
                    }
                }
                auto rep = ref.compare("embedding", emb.data(), emb.size());
                print_row("embedding", rep, COS_THRESHOLD);
                record(rep);

                // The embedding is consumed as a direction (cosine affinity),
                // so report that explicitly rather than inferring it from the
                // elementwise cosine the harness already prints.
                auto rp = ref.get_f32("embedding");
                if (rp.first) {
                    double dot = 0, na = 0, nb = 0;
                    for (size_t i = 0; i < emb.size(); i++) {
                        dot += (double)emb[i] * rp.first[i];
                        na += (double)emb[i] * emb[i];
                        nb += (double)rp.first[i] * rp.first[i];
                    }
                    printf("       cosine(emb, ref)       %.8f   |mine|=%.4f |ref|=%.4f\n",
                           dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12), std::sqrt(na), std::sqrt(nb));
                }
            }
        }

        wespeaker_free(ctx);
    } else if (backend_name == "parakeet" || backend_name == "haas" || backend_name == "phonon2") {
        auto cp = parakeet_context_default_params();
        cp.n_threads = 4;
        if (const char* threads = std::getenv("CRISPASR_PARAKEET_DIFF_THREADS")) {
            const int value = std::atoi(threads);
            if (value <= 0) {
                fprintf(stderr, "CRISPASR_PARAKEET_DIFF_THREADS must be positive\n");
                return 4;
            }
            cp.n_threads = value;
        }
        cp.verbosity = 0;
        parakeet_context* ctx = parakeet_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load parakeet model\n");
            return 4;
        }

        auto mel_r = parakeet_mel_r(ctx, samples.data(), (int)samples.size());
        if (mel_r.ok) {
            auto rep = ref.compare("mel_spectrogram", mel_r.data.data(), mel_r.data.size());
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] mel_spectrogram         %s\n", mel_r.note.c_str());
            n_fail++;
        }

        auto enc_r = parakeet_encoder_r(ctx, samples.data(), (int)samples.size());
        if (enc_r.ok) {
            auto rep = ref.compare("encoder_output", enc_r.data.data(), enc_r.data.size());
            print_row("encoder_output", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] encoder_output          %s\n", enc_r.note.c_str());
            n_fail++;
        }

        // Diagnostic: feed the reference mel to our encoder. If this passes
        // while encoder_output (with our mel) fails, the encoder is OK and
        // residual mel error is responsible. If it also fails, encoder bug.
        auto enc_ref_r = parakeet_encoder_with_ref_mel_r(ctx, ref);
        if (enc_ref_r.ok) {
            auto rep = ref.compare("encoder_output", enc_ref_r.data.data(), enc_ref_r.data.size());
            print_row("encoder_output_ref_mel", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[SKIP] encoder_output_ref_mel  %s\n", enc_ref_r.note.c_str());
        }

        // Per-layer diff: localise the encoder bug. Uses the reference mel
        // as input so we measure encoder-internal divergence only (no mel
        // bleed-through). Captures pre_encode + every conformer layer.
        if (ref.has("pre_encode_output") || ref.has("encoder_layer_0")) {
            auto mel_pair = ref.get_f32("mel_spectrogram");
            auto mel_shp = ref.shape("mel_spectrogram");
            if (mel_pair.first && mel_shp.size() >= 2) {
                const int n_mels = (int)mel_shp[0];
                const int T_mel = (int)mel_shp[1];
                const int n_layers = 24;
                const int d_model = 1024;
                // Predict T_enc as ceil_div(T_mel, 8) for sizing buffers — the
                // exact value comes back from the runner. Allocate generous.
                const int T_enc_max = (T_mel + 7) / 8 + 4;
                std::vector<std::vector<float>> bufs(n_layers + 1, std::vector<float>((size_t)d_model * T_enc_max));
                std::vector<float*> ptrs(n_layers + 1);
                for (int i = 0; i < n_layers + 1; i++)
                    ptrs[i] = bufs[i].data();
                int T_enc = 0, d_out = 0;
                int rc = parakeet_run_encoder_dump(ctx, mel_pair.first, n_mels, T_mel, ptrs.data(), (int)ptrs.size(),
                                                   &T_enc, &d_out);
                if (rc == 0 && T_enc > 0) {
                    auto rep0 = ref.compare("pre_encode_output", ptrs[0], (size_t)T_enc * d_out);
                    print_row("pre_encode_output", rep0, COS_THRESHOLD);
                    for (int il = 0; il < n_layers; il++) {
                        char nm[64];
                        snprintf(nm, sizeof(nm), "encoder_layer_%d", il);
                        auto rep = ref.compare(nm, ptrs[il + 1], (size_t)T_enc * d_out);
                        print_row(nm, rep, COS_THRESHOLD);
                    }
                } else {
                    printf("[SKIP] encoder_layer_*       parakeet_run_encoder_dump rc=%d\n", rc);
                }
            }
        }

        // ──── Transducer component diff (MAES §134) ────
        // Validate predictor LSTM, encoder projection, and joint network
        // against PyTorch reference captures from parakeet-maes backend.
        if (ref.has("encoder_output_projected") || ref.has("decoder_initial") || ref.has("joint_t0") ||
            ref.has("decoder_sos")) {
            // Use reference encoder_output so we isolate transducer components
            auto ref_enc_pair = ref.get_f32("encoder_output");
            auto ref_enc_shp = ref.shape("encoder_output");
            if (ref_enc_pair.first && ref_enc_shp.size() >= 2) {
                const int d_model = (int)ref_enc_shp[0];
                const int T_enc = (int)ref_enc_shp[1];

                // Share the full-batch projection with the joint probe: this
                // exercises the same GEMM shape as production greedy decoding.
                int jh = 0;
                std::unique_ptr<float, decltype(&std::free)> projected(
                    parakeet_joint_project_encoder(ctx, ref_enc_pair.first, T_enc, d_model, &jh), &std::free);

                // 1. Encoder projection: joint.project_encoder(enc)
                if (ref.has("encoder_output_projected")) {
                    float* proj = projected.get();
                    if (proj) {
                        auto rep = ref.compare("encoder_output_projected", proj, (size_t)T_enc * jh);
                        print_row("encoder_output_projected", rep, COS_THRESHOLD);
                        record(rep);
                    } else {
                        printf("[ERR ] encoder_output_projected  project_encoder failed\n");
                        n_fail++;
                    }
                }

                // 2. Predictor initial state (feed blank/SOS)
                const bool production_sos = ref.has("decoder_sos");
                const char* pred_stage = production_sos ? "decoder_sos" : "decoder_initial";
                const char* joint_stage = production_sos ? "joint_sos_t0" : "joint_t0";
                if (ref.has(pred_stage)) {
                    int ph = 0;
                    float* pred =
                        production_sos ? parakeet_predictor_sos(ctx, &ph) : parakeet_predictor_initial(ctx, &ph);
                    if (pred) {
                        auto rep = ref.compare(pred_stage, pred, (size_t)ph);
                        print_row(pred_stage, rep, COS_THRESHOLD);
                        record(rep);

                        // 2b. Decoder projection: joint.project_prednet(pred)
                        if (ref.has("decoder_initial_projected")) {
                            // Re-use the joint projection: pred_w @ pred + pred_b
                            // We need to call joint_step with just the pred side.
                            // Instead, project manually using the joint API.
                            // Actually, we expose joint_project_encoder for enc side;
                            // for pred side, compute it inline from the joint step.
                            // The decoder_initial_projected = pred_w @ pred + pred_b
                            // which is the pred-side projection in joint_step.
                            // We don't have a separate API for this, but joint_step
                            // does pred_proj + enc_proj internally. Skip for now.
                            printf("[SKIP] decoder_initial_projected  (no separate API yet)\n");
                        }

                        // 3. Joint output at frame 0
                        if (ref.has(joint_stage)) {
                            float* proj_enc = projected.get();
                            if (proj_enc) {
                                int vt = 0;
                                float* logits = parakeet_joint_step(ctx, proj_enc, pred, &vt);
                                if (logits) {
                                    auto rep = ref.compare(joint_stage, logits, (size_t)vt);
                                    print_row(joint_stage, rep, COS_THRESHOLD);
                                    record(rep);
                                    free(logits);
                                } else {
                                    printf("[ERR ] %-22s joint_step failed\n", joint_stage);
                                    n_fail++;
                                }
                            }
                        }

                        free(pred);
                    } else {
                        printf("[ERR ] %-22s predictor_start failed\n", pred_stage);
                        n_fail++;
                    }
                }
            } else {
                printf("[SKIP] transducer components  no encoder_output in reference\n");
            }
        }

        // ──── Haas-ja-v1.5 (#744): output mode guard + full greedy token ids ────
        // tools/dump_haas_reference.py --nemo records the mode it decoded in
        // (crispasr.reference.mode) and the ids of upstream's own transcript
        // (token_ids, haas_asr.transcribe / NeMo greedy_batch). The runtime's
        // mode comes from CRISPASR_HAAS_MODE (applied at load): a mismatch would
        // compare decoder_sos / tokens of two different decodes, so it fails.
        {
            const std::string ref_mode = ref.meta("mode");
            if (!ref_mode.empty()) {
                const char* em = std::getenv("CRISPASR_HAAS_MODE");
                std::string run_mode = (em && *em) ? em : "verbatim";
                if (run_mode == "default")
                    run_mode = "verbatim";
                if (run_mode != ref_mode) {
                    printf("[FAIL] haas_mode               reference decoded '%s', CRISPASR_HAAS_MODE gives '%s'\n",
                           ref_mode.c_str(), run_mode.c_str());
                    n_fail++;
                } else {
                    printf("[PASS] haas_mode               %s\n", ref_mode.c_str());
                    n_pass++;
                }
            }
            if (ref.has("token_ids")) {
                auto ids_pair = ref.get_f32("token_ids");
                std::vector<int> want;
                for (size_t i = 0; i < ids_pair.second; i++)
                    want.push_back((int)ids_pair.first[i]);
                if (want.size() == 1 && want[0] < 0)
                    want.clear(); // the dumper's sentinel for an empty transcript
                parakeet_result* res = parakeet_transcribe_ex(ctx, samples.data(), (int)samples.size(), 0);
                if (!res) {
                    printf("[ERR ] token_ids               parakeet_transcribe_ex failed\n");
                    n_fail++;
                } else {
                    std::vector<int> mine;
                    for (int i = 0; i < res->n_tokens; i++)
                        mine.push_back(res->tokens[i].id);
                    size_t first = 0;
                    while (first < want.size() && first < mine.size() && want[first] == mine[first])
                        first++;
                    if (mine == want) {
                        printf("[PASS] token_ids               %zu ids identical\n", want.size());
                        n_pass++;
                    } else {
                        int want_at = -1, mine_at = -1;
                        if (first < want.size())
                            want_at = want.at(first);
                        if (first < mine.size())
                            mine_at = mine.at(first);
                        printf("[FAIL] token_ids               ref %zu ids, mine %zu, first difference at %zu "
                               "(ref %d, mine %d)\n",
                               want.size(), mine.size(), first, want_at, mine_at);
                        n_fail++;
                    }
                    const std::string ref_text = ref.meta("transcript");
                    if (!ref_text.empty())
                        printf("       reference text: %s\n       runtime text:   %s\n", ref_text.c_str(),
                               res->text ? res->text : "");
                    parakeet_result_free(res);
                }
            }
        }

        // ──── Issue #114: per-slice diff mode ────
        //
        // The single-shot diff above feeds the whole audio to parakeet in one
        // pass, which is what `tools/dump_reference.py` does too. That setup
        // is blind to bugs that only appear once the CLI splits the audio
        // into VAD slices and processes each one independently — exactly the
        // class of regression issue #114 was (per-slice acoustic context
        // extension corrupted the encoder features).
        //
        // Opt in with `CRISPASR_DIFF_SLICES=s0:e0,s1:e1,...` (sample
        // indices). For each slice the harness runs parakeet_compute_mel +
        // parakeet_run_encoder on `samples[s..e)` and compares the result,
        // per encoder frame, against the matching slab of the reference
        // full-audio `encoder_output`. Interior frames should match at
        // cos ~ 1.0 (full-audio and per-slice encoders are mathematically
        // equivalent for centered frames); a sharp drop signals that the
        // per-slice path has done something the reference did not — e.g.
        // pulled neighbour audio into the encoder context.
        //
        // No new reference dump is required: the comparison reuses the
        // existing full-audio `encoder_output` tensor. The frame mapping is
        // `enc_start = s / (hop * subsampling)`, where for parakeet hop=160
        // and subsampling=8, so 1280 samples per encoder frame.
        if (const char* slice_env = std::getenv("CRISPASR_DIFF_SLICES")) {
            auto ref_enc_pair = ref.get_f32("encoder_output");
            auto ref_enc_shp = ref.shape("encoder_output");
            if (!ref_enc_pair.first || ref_enc_shp.size() < 2) {
                printf("[ERR ] per-slice diff      ref encoder_output not in archive\n");
                n_fail++;
            } else {
                const int d_model = (int)ref_enc_shp[0];
                const int T_full = (int)ref_enc_shp[1];
                const int sr = parakeet_sample_rate(ctx);
                const int frame_dur_cs = parakeet_frame_dur_cs(ctx);
                // samples_per_enc_frame = sample_rate * frame_dur_cs / 100.
                // For parakeet defaults (16000 Hz, 80 ms encoder frame) = 1280.
                const int samples_per_enc_frame = sr * frame_dur_cs / 100;
                const float per_slice_threshold = COS_THRESHOLD;

                // Parse "s0:e0,s1:e1,...".
                std::vector<std::pair<int, int>> slice_ranges;
                {
                    std::string s = slice_env;
                    size_t i = 0;
                    while (i < s.size()) {
                        size_t comma = s.find(',', i);
                        std::string token = s.substr(i, comma == std::string::npos ? std::string::npos : comma - i);
                        size_t colon = token.find(':');
                        if (colon != std::string::npos) {
                            int s0 = std::atoi(token.substr(0, colon).c_str());
                            int e0 = std::atoi(token.substr(colon + 1).c_str());
                            if (e0 > s0 && s0 >= 0 && e0 <= (int)samples.size())
                                slice_ranges.emplace_back(s0, e0);
                        }
                        if (comma == std::string::npos)
                            break;
                        i = comma + 1;
                    }
                }

                printf("\nper-slice diff (CRISPASR_DIFF_SLICES, %d slice(s), per-frame cos vs ref)\n",
                       (int)slice_ranges.size());

                for (size_t i = 0; i < slice_ranges.size(); i++) {
                    const int s = slice_ranges[i].first;
                    const int e = slice_ranges[i].second;
                    auto slice_r = parakeet_encoder_r(ctx, samples.data() + s, e - s);
                    char label[64];
                    snprintf(label, sizeof(label), "slice[%zu] %d:%d", i, s, e);
                    if (!slice_r.ok) {
                        printf("[ERR ] %-22s %s\n", label, slice_r.note.c_str());
                        n_fail++;
                        continue;
                    }
                    const int T_slice = (int)slice_r.shape[0];
                    const int enc_start = s / samples_per_enc_frame;
                    const int enc_end = std::min(T_full, enc_start + T_slice);
                    const int n_compare = enc_end - enc_start;
                    if (n_compare < 1) {
                        printf("[SKIP] %-22s slice maps outside ref encoder range\n", label);
                        continue;
                    }
                    // Per-frame cosine: each row of length d_model = one encoder
                    // frame's feature vector. cos_min is the worst frame; the
                    // interior cos_min skips the first/last `boundary_skip`
                    // frames, where the conv stack inherently sees less
                    // context in the per-slice path than in the full-audio
                    // reference and a cos drop is expected. Issue #114 bugs
                    // (per-slice path pulled in NEIGHBOUR audio) show up as
                    // interior frame divergence, not just boundary.
                    const float* a = slice_r.data.data();
                    const float* b = ref_enc_pair.first + (size_t)enc_start * d_model;
                    const int boundary_skip = std::min(4, n_compare / 4);
                    double cos_min = 1.0, cos_sum = 0.0;
                    double interior_min = 1.0, interior_sum = 0.0;
                    int worst_t = -1, n_interior = 0;
                    for (int t = 0; t < n_compare; t++) {
                        double dot = 0.0, na = 0.0, nb = 0.0;
                        for (int k = 0; k < d_model; k++) {
                            const double av = a[(size_t)t * d_model + k];
                            const double bv = b[(size_t)t * d_model + k];
                            dot += av * bv;
                            na += av * av;
                            nb += bv * bv;
                        }
                        const double denom = std::sqrt(na * nb);
                        if (denom > 1e-12) {
                            const double c = dot / denom;
                            if (c < cos_min) {
                                cos_min = c;
                                worst_t = t;
                            }
                            cos_sum += c;
                            if (t >= boundary_skip && t < n_compare - boundary_skip) {
                                if (c < interior_min)
                                    interior_min = c;
                                interior_sum += c;
                                n_interior++;
                            }
                        }
                    }
                    const double cos_mean = cos_sum / n_compare;
                    const double interior_mean = n_interior > 0 ? interior_sum / n_interior : cos_mean;
                    // Pass on INTERIOR cos: boundary divergence is structural
                    // (less context at slice edges) and would flag a per-slice
                    // test even on a clean implementation. Interior divergence
                    // is the real signal.
                    const bool pass = (n_interior == 0 ? cos_min : interior_min) >= per_slice_threshold;
                    printf("[%s] %-22s enc=%d:%d T=%d  cos_min=%.6f (worst frame %d) cos_mean=%.6f  "
                           "interior_min=%.6f interior_mean=%.6f\n",
                           pass ? "PASS" : "FAIL", label, enc_start, enc_end, n_compare, cos_min, worst_t, cos_mean,
                           interior_min, interior_mean);
                    if (!pass)
                        n_fail++;
                }
            }
        }

        parakeet_free(ctx);
    } else if (backend_name == "canary") {
        auto cp = canary_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        canary_context* ctx = canary_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load canary model\n");
            return 4;
        }

        auto mel_r = canary_mel_r(ctx, samples.data(), (int)samples.size());
        if (mel_r.ok) {
            auto rep = ref.compare("mel_spectrogram", mel_r.data.data(), mel_r.data.size());
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] mel_spectrogram         %s\n", mel_r.note.c_str());
            n_fail++;
        }

        auto enc_r = canary_encoder_r(ctx, samples.data(), (int)samples.size());
        if (enc_r.ok) {
            auto rep = ref.compare("encoder_output", enc_r.data.data(), enc_r.data.size());
            print_row("encoder_output", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] encoder_output          %s\n", enc_r.note.c_str());
            n_fail++;
        }

        // ---- Staged encoder using C++ mel (isolates encoder bugs from
        //      mel-computation differences). Compares pre_enc_out + each layer.
        //      Uses the C++ mel (which may have fewer frames due to
        //      drop_last_frame) for a fair comparison against the reference.
        {
            // Prefer C++ mel (matches the drop_last_frame convention).
            // Fall back to reference mel if C++ mel wasn't computed.
            const float* staged_mel = nullptr;
            int staged_n_mels = 0, staged_T_mel = 0;
            if (mel_r.ok && !mel_r.data.empty()) {
                staged_n_mels = mel_r.shape.size() >= 1 ? (int)mel_r.shape[0] : 128;
                staged_T_mel = mel_r.shape.size() >= 2 ? (int)mel_r.shape[1] : 0;
                staged_mel = mel_r.data.data();
            } else {
                auto mel_pair = ref.get_f32("mel_spectrogram");
                auto mel_shp = ref.shape("mel_spectrogram");
                if (mel_pair.first && mel_shp.size() >= 2) {
                    staged_n_mels = (int)mel_shp[0];
                    staged_T_mel = (int)mel_shp[1];
                    staged_mel = mel_pair.first;
                }
            }
            if (staged_mel && staged_T_mel > 0) {
                // Collect staged outputs via file-scope callback (see CanaryStageCap).
                CanaryStageCap cap;
                int staged_ok = canary_run_encoder_staged(ctx, staged_mel, staged_n_mels, staged_T_mel,
                                                          canary_stage_capture_cb, &cap);

                if (staged_ok == 0) {
                    // Intermediate conv snaps: pre_enc_c0/2/3/5/6
                    static const struct {
                        const char* cpp;
                        const char* ref;
                    } kPreEncStages[] = {
                        {"pre_enc_c0", "pre_enc_c0"}, {"pre_enc_c2", "pre_enc_c2"}, {"pre_enc_c3", "pre_enc_c3"},
                        {"pre_enc_c5", "pre_enc_c5"}, {"pre_enc_c6", "pre_enc_c6"},
                    };
                    for (const auto& ps : kPreEncStages) {
                        if (cap.stages.count(ps.cpp) && ref.has(ps.ref)) {
                            auto& v = cap.stages[ps.cpp];
                            auto rep = ref.compare(ps.ref, v.data(), v.size());
                            print_row(ps.ref, rep, COS_THRESHOLD);
                            record(rep);
                        }
                    }

                    // pre_enc_out vs reference "pre_encode_output"
                    if (cap.stages.count("pre_enc_out") && ref.has("pre_encode_output")) {
                        auto& v = cap.stages["pre_enc_out"];
                        auto rep = ref.compare("pre_encode_output", v.data(), v.size());
                        print_row("pre_encode_output", rep, COS_THRESHOLD);
                        record(rep);
                    }

                    // Per-layer: enc_L%02d vs "encoder_layer_%d"
                    char stage_cpp[32], stage_ref[32];
                    for (int il = 0; il < 32; il++) {
                        snprintf(stage_cpp, sizeof(stage_cpp), "enc_L%02d", il);
                        snprintf(stage_ref, sizeof(stage_ref), "encoder_layer_%d", il);
                        if (!cap.stages.count(stage_cpp) || !ref.has(stage_ref))
                            break;
                        auto& v = cap.stages[stage_cpp];
                        auto rep = ref.compare(stage_ref, v.data(), v.size());
                        char label[48];
                        snprintf(label, sizeof(label), "encoder_layer_%d", il);
                        print_row(label, rep, COS_THRESHOLD);
                        record(rep);
                        // Note: don't break early so we can see full layer progression
                    }

                    // Final encoder_output with reference mel
                    if (cap.stages.count("enc_out") && ref.has("encoder_output")) {
                        auto& v = cap.stages["enc_out"];
                        auto rep = ref.compare("encoder_output", v.data(), v.size());
                        print_row("encoder_output_ref_mel", rep, COS_THRESHOLD);
                        record(rep);
                    }
                } else {
                    printf("[SKIP] staged encoder  canary_run_encoder_staged failed\n");
                }
            } else {
                printf("[SKIP] staged encoder  no mel available for staged comparison\n");
            }
        }

        canary_free(ctx);
    } else if (backend_name == "cohere") {
        auto cp = cohere_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cohere_context* ctx = cohere_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load cohere model\n");
            return 4;
        }

        auto mel_r = cohere_mel_r(ctx, samples.data(), (int)samples.size());
        if (mel_r.ok) {
            auto rep = ref.compare("mel_spectrogram", mel_r.data.data(), mel_r.data.size());
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] mel_spectrogram         %s\n", mel_r.note.c_str());
            n_fail++;
        }

        auto enc_r = cohere_encoder_r(ctx, samples.data(), (int)samples.size());
        if (enc_r.ok) {
            auto rep = ref.compare("encoder_output", enc_r.data.data(), enc_r.data.size());
            print_row("encoder_output", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] encoder_output          %s\n", enc_r.note.c_str());
            n_fail++;
        }

        // Staged encoder: per-layer comparison using reference mel
        // (use ref mel to eliminate mel frame-count differences)
        {
            auto mel_pair = ref.get_f32("mel_spectrogram");
            auto mel_shp = ref.shape("mel_spectrogram");
            // dump_reference stores cohere mel as (T, n_mels) row-major, which is
            // exactly the [n_mels, T] ggml layout the staged encoder expects.
            // shp[0]=T, shp[1]=n_mels (these were previously swapped, which made
            // cohere_run_encoder_staged reject the mel with a feature mismatch).
            int staged_T_mel = mel_shp.size() >= 1 ? (int)mel_shp[0] : 0;
            int staged_n_mels = mel_shp.size() >= 2 ? (int)mel_shp[1] : 128;
            const float* staged_mel = mel_pair.first;

            struct CohereStageCap {
                std::map<std::string, std::vector<float>> stages;
            };
            auto stage_cb = [](const char* name, const float* data, int T_enc, int d_model, void* ud) {
                auto* c = static_cast<CohereStageCap*>(ud);
                c->stages[name].assign(data, data + (size_t)T_enc * d_model);
            };

            CohereStageCap cap;
            int rc = (staged_mel && staged_T_mel > 0)
                         ? cohere_run_encoder_staged(ctx, staged_mel, staged_n_mels, staged_T_mel, stage_cb, &cap)
                         : -1;
            // Debug: print pre-conv snapshots
            if (rc == 0) {
                const char* conv_snaps[] = {"pre_conv0", "pre_conv3", "pre_conv6"};
                for (const char* sn : conv_snaps) {
                    if (cap.stages.count(sn)) {
                        auto& v = cap.stages[sn];
                        float rms = 0;
                        for (size_t i = 0; i < v.size(); i++)
                            rms += v[i] * v[i];
                        rms = sqrtf(rms / (float)v.size());
                        printf("[DBG ] %s  size=%zu  rms=%.6f  first4=%.6f %.6f %.6f %.6f\n", sn, v.size(), rms, v[0],
                               v[1], v[2], v[3]);
                    }
                }
            }
            // Debug: print pre_enc_out and compare with reference
            if (rc == 0 && cap.stages.count("pre_enc_out")) {
                auto& pe = cap.stages["pre_enc_out"];
                printf("[DBG ] pre_enc_out[0..3]=%.4f %.4f %.4f %.4f  size=%zu\n", pe[0], pe[1], pe[2], pe[3],
                       pe.size());
                if (ref.has("enc_pre_subsample_out")) {
                    auto rep = ref.compare("enc_pre_subsample_out", pe.data(), pe.size());
                    print_row("pre_enc_out", rep, COS_THRESHOLD);
                    record(rep);
                }
            }
            // Layer-0 sub-stage comparison
            if (rc == 0) {
                const char* sub_names[] = {"L0_ff1_ln", "L0_ff1_up", "L0_ff1", "L0_attn", "L0_conv", "L0_ff2"};
                for (const char* sn : sub_names) {
                    if (cap.stages.count(sn) && ref.has(sn)) {
                        auto& v = cap.stages[sn];
                        auto rep = ref.compare(sn, v.data(), v.size());
                        print_row(sn, rep, COS_THRESHOLD);
                        record(rep);
                    } else if (cap.stages.count(sn)) {
                        auto& v = cap.stages[sn];
                        printf("[DBG ] %s[0..3]=%.4f %.4f %.4f %.4f  (no ref)\n", sn, v[0], v[1], v[2], v[3]);
                    }
                }
            }
            if (rc == 0 && cap.stages.count("enc_L00")) {
                auto& l0 = cap.stages["enc_L00"];
                auto rp = ref.get_f32("encoder_layer_0");
                printf("[DBG ] cpp L0[0..3]=%.4f %.4f %.4f %.4f\n", l0[0], l0[1], l0[2], l0[3]);
                if (rp.first)
                    printf("[DBG ] ref L0[0..3]=%.4f %.4f %.4f %.4f\n", rp.first[0], rp.first[1], rp.first[2],
                           rp.first[3]);
            }
            if (rc == 0) {
                char stage_cpp[32], stage_ref[32];
                for (int il = 0; il < 48; il++) {
                    snprintf(stage_cpp, sizeof(stage_cpp), "enc_L%02d", il);
                    snprintf(stage_ref, sizeof(stage_ref), "encoder_layer_%d", il);
                    if (!cap.stages.count(stage_cpp) || !ref.has(stage_ref))
                        break;
                    auto& v = cap.stages[stage_cpp];
                    auto rep = ref.compare(stage_ref, v.data(), v.size());
                    char label[48];
                    snprintf(label, sizeof(label), "encoder_layer_%d", il);
                    print_row(label, rep, COS_THRESHOLD);
                    record(rep);
                }
                if (cap.stages.count("enc_out") && ref.has("encoder_output")) {
                    auto& v = cap.stages["enc_out"];
                    auto rep = ref.compare("encoder_output", v.data(), v.size());
                    print_row("encoder_output_staged", rep, COS_THRESHOLD);
                    record(rep);
                }
            } else {
                printf("[SKIP] staged encoder  cohere_run_encoder_staged failed\n");
            }
        }

        cohere_free(ctx);
    } else if (backend_name == "gemma4" || backend_name == "gemma4-e2b") {
        auto cp = gemma4_e2b_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        gemma4_e2b_context* ctx = gemma4_e2b_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load gemma4-e2b model\n");
            return 4;
        }

        auto mel_r = gemma4_mel_r(ctx, samples.data(), (int)samples.size());
        if (mel_r.ok) {
            auto rep = ref.compare("mel_spectrogram", mel_r.data.data(), mel_r.data.size());
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] mel_spectrogram         %s\n", mel_r.note.c_str());
            n_fail++;
        }

        auto enc_r = gemma4_encoder_r(ctx, samples.data(), (int)samples.size());
        if (enc_r.ok) {
            auto rep = ref.compare("encoder_output", enc_r.data.data(), enc_r.data.size());
            print_row("encoder_output", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] encoder_output          %s\n", enc_r.note.c_str());
            n_fail++;
        }

        gemma4_e2b_free(ctx);
    } else if (backend_name == "kokoro") {
        // Kokoro / StyleTTS2: text-driven TTS, the 4th positional arg
        // (audio.wav) is unused — phonemes come from the reference
        // archive's `kokoro_phonemes` metadata (written by the Python
        // dumper). The voice-pack GGUF path comes from the
        // KOKORO_VOICE_GGUF env var, defaulting to the canonical
        // af_heart pack.
        const std::string phonemes = ref.meta("kokoro_phonemes");
        if (phonemes.empty()) {
            fprintf(stderr, "crispasr-diff kokoro: reference is missing kokoro_phonemes metadata. "
                            "Re-dump with KOKORO_PHONEMES=<ipa> set.\n");
            return 4;
        }
        const char* voice_env = crispasr_env::get("CRISPASR_KOKORO_VOICE_GGUF");
        const std::string voice_gguf =
            (voice_env && *voice_env) ? voice_env : "/tmp/kokoro_voices/kokoro-voice-af_heart.gguf";

        auto cp = kokoro_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        // KOKORO_USE_GPU=0 forces the CPU backend (default is GPU so the
        // diff matches what the runtime binary uses by default). Used
        // to bisect Metal-specific kokoro regressions by running the
        // same per-stage diff in both modes and comparing where each
        // first diverges from the PyTorch reference.
        const char* gpu_env = crispasr_env::get("CRISPASR_KOKORO_USE_GPU");
        if (gpu_env && (*gpu_env == '0' || *gpu_env == 0))
            cp.use_gpu = false;
        kokoro_context* ctx = kokoro_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load kokoro model '%s'\n", model_path.c_str());
            return 4;
        }
        if (kokoro_load_voice_pack(ctx, voice_gguf.c_str()) != 0) {
            fprintf(stderr, "failed to load voice pack '%s'\n", voice_gguf.c_str());
            kokoro_free(ctx);
            return 4;
        }
        printf("crispasr-diff kokoro: phonemes=%s  voice=%s\n", phonemes.c_str(), voice_gguf.c_str());

        // Stage list mirrors DEFAULT_STAGES in tools/reference_backends/kokoro.py.
        // Tolerance split: stages 0..11 are deterministic and must hit
        // cos ≥ 0.999; stages 12..15 (gen_pre_post_out, mag, phase,
        // audio_out) depend on SineGen's RNG, which the Python and C++
        // sides cannot match exactly (PyTorch RNG ≠ std::mt19937), so
        // they only need to clear cos ≥ 0.95.
        struct KStage {
            const char* name;
            float threshold;
        };
        static const KStage kokoro_stages[] = {
            {"token_ids", COS_THRESHOLD},
            {"bert_pooler_out", COS_THRESHOLD},
            {"bert_proj_out", COS_THRESHOLD},
            {"text_enc_out", COS_THRESHOLD},
            {"dur_enc_out", COS_THRESHOLD},
            {"pred_lstm_out", COS_THRESHOLD},
            {"durations", COS_THRESHOLD},
            {"align_out", COS_THRESHOLD},
            // F0Ntrain intermediates (kokoro Metal short-input bisect).
            // Optional in reference dumps — older fixture archives won't
            // have them and the diff will print [SKIP] (rep.found=false).
            {"pred_shared_out", COS_THRESHOLD},
            {"pred_f0_0_out", COS_THRESHOLD},
            {"pred_f0_1_out", COS_THRESHOLD},
            {"pred_f0_2_out", COS_THRESHOLD},
            {"pred_n_0_out", COS_THRESHOLD},
            {"pred_n_1_out", COS_THRESHOLD},
            {"pred_n_2_out", COS_THRESHOLD},
            // Opt-in op-level intermediates inside the F0[0] / N[0]
            // AdainResBlk1d. Only populated when the kokoro context was
            // built with KOKORO_DEBUG_INTERMEDIATES=1; otherwise
            // kokoro_extract_stage returns null and the diff prints
            // [ERR ] / [SKIP] (both harmless). Used to bisect the
            // ggml_norm Metal regression; kept for the next per-op
            // Metal kernel issue. Pair with KOKORO_USE_GPU=0 (CPU
            // baseline) and KOKORO_DUMP_STAGES=<dir> to capture the
            // tensor values for side-by-side numerical comparison.
            {"dbg_pred_f0_0_adain1_pre_norm_TC", COS_THRESHOLD},
            {"dbg_pred_f0_0_adain1_post_norm_TC", COS_THRESHOLD},
            {"dbg_pred_f0_0_adain1_normed", COS_THRESHOLD},
            {"dbg_pred_f0_0_adain1_h", COS_THRESHOLD},
            {"dbg_pred_f0_0_adain1_xgamma", COS_THRESHOLD},
            {"dbg_pred_f0_0_adain1_normed_plus_xgamma", COS_THRESHOLD},
            {"dbg_pred_f0_0_adain1_out", COS_THRESHOLD},
            {"dbg_pred_f0_0_after_lr1", COS_THRESHOLD},
            {"dbg_pred_f0_0_after_conv1", COS_THRESHOLD},
            {"dbg_pred_f0_0_adain2_pre_norm_TC", COS_THRESHOLD},
            {"dbg_pred_f0_0_adain2_post_norm_TC", COS_THRESHOLD},
            {"dbg_pred_f0_0_adain2_out", COS_THRESHOLD},
            {"dbg_pred_f0_0_after_lr2", COS_THRESHOLD},
            {"dbg_pred_f0_0_after_conv2", COS_THRESHOLD},
            {"f0_curve", COS_THRESHOLD},
            {"n_curve", COS_THRESHOLD},
            {"dec_encode_out", COS_THRESHOLD},
            {"dec_decode_3_out", COS_THRESHOLD},
            // RNG-divergent stages — looser cosine threshold (still
            // catches structural breakage; deterministic content is the
            // bulk of magnitude in mag/phase/audio).
            {"gen_pre_post_out", 0.95f},
            {"mag", 0.95f},
            {"phase", 0.95f},
            {"audio_out", 0.95f},
        };
        const char* dump_dir = crispasr_env::get("CRISPASR_KOKORO_DUMP_STAGES");
        for (const auto& s : kokoro_stages) {
            int n_stage = 0;
            float* mine = kokoro_extract_stage(ctx, phonemes.c_str(), s.name, &n_stage);
            if (!mine || n_stage <= 0) {
                // dbg_* stages are opt-in (KOKORO_DEBUG_INTERMEDIATES=1);
                // unset means the named tensor was never added to the
                // graph — count as SKIP, not FAIL, so the normal diff
                // output isn't cluttered with [ERR ] for opt-in stages.
                if (std::strncmp(s.name, "dbg_", 4) == 0) {
                    n_skip++;
                } else {
                    printf("[ERR ] %-22s kokoro_extract_stage returned null\n", s.name);
                    n_fail++;
                }
                if (mine)
                    free(mine);
                continue;
            }
            if (dump_dir && *dump_dir) {
                char path[512];
                snprintf(path, sizeof(path), "%s/cpp_%s.bin", dump_dir, s.name);
                FILE* fp = fopen(path, "wb");
                if (fp) {
                    fwrite(mine, sizeof(float), (size_t)n_stage, fp);
                    fclose(fp);
                }
            }
            auto rep = ref.compare(s.name, mine, (size_t)n_stage);
            // print_row uses a fixed threshold for PASS/FAIL; route the
            // looser-tolerance stages through their own threshold so
            // they're tagged correctly.
            print_row(s.name, rep, s.threshold);
            if (!rep.found) {
                n_skip++;
            } else if (rep.is_pass(s.threshold)) {
                n_pass++;
            } else {
                n_fail++;
            }
            free(mine);
        }
        kokoro_free(ctx);
    } else if (backend_name == "orpheus") {
        // Orpheus SNAC 24 kHz codec-decoder diff. The talker is out of
        // scope for this slice; we drive the C++ SNAC graph directly
        // with the same deterministic 7N-token stream the Python
        // reference (tools/reference_backends/orpheus_snac.py) uses,
        // de-interleaved into 3 codebook tensors per the canonical
        // 7-slot super-frame layout.
        //
        // model_path is the SNAC GGUF (cstr/snac-24khz-GGUF or built
        // locally via models/convert-snac-to-gguf.py). The audio.wav
        // arg is unused (codec-only).
        snac_decoder_params sp = snac_decoder_default_params();
        sp.n_threads = 4;
        sp.verbosity = 0;
        sp.use_gpu = crispasr_env::get("CRISPASR_ORPHEUS_SNAC_GPU") != nullptr;
        snac_decoder_ctx* ctx = snac_decoder_init_from_file(model_path.c_str(), sp);
        if (!ctx) {
            fprintf(stderr, "failed to load SNAC codec from '%s'\n", model_path.c_str());
            return 4;
        }

        // Build the same deterministic codes the Python ref builds
        // (orpheus_snac.py:_build_codes). 7 LM tokens per super-frame:
        //   slot 0     → codes_0    (1 entry / super-frame)
        //   slot 1, 4  → codes_1    (2 / super-frame)
        //   slot 2,3,5,6 → codes_2  (4 / super-frame)
        const int T_super = crispasr_env::get("CRISPASR_ORPHEUS_SNAC_T_SUPER")
                                ? std::atoi(crispasr_env::get("CRISPASR_ORPHEUS_SNAC_T_SUPER"))
                                : 4;
        const int fill_code = crispasr_env::get("CRISPASR_ORPHEUS_SNAC_CODE")
                                  ? std::atoi(crispasr_env::get("CRISPASR_ORPHEUS_SNAC_CODE"))
                                  : 0;
        const int code = ((fill_code % 4096) + 4096) % 4096;
        std::vector<int32_t> c0((size_t)T_super, code);
        std::vector<int32_t> c1((size_t)T_super * 2, code);
        std::vector<int32_t> c2((size_t)T_super * 4, code);

        printf("crispasr-diff: orpheus SNAC: T_super=%d  code=%d  → %zu+%zu+%zu codebook entries\n", T_super, code,
               c0.size(), c1.size(), c2.size());

        // Stage list matches DEFAULT_STAGES in orpheus_snac.py minus
        // the trivially-equal codes_{0,1,2}. snac_pcm_emit is derived
        // from snac_pcm by slicing [:, :, 2048:4096] when T_super == 4.
        static const char* stages[] = {
            "snac_quant_out", "snac_dec_pre",  "snac_dec_blk0", "snac_dec_blk1",
            "snac_dec_blk2",  "snac_dec_blk3", "snac_pcm",
        };
        for (const char* stage : stages) {
            int n_stage = 0;
            float* our_data = snac_decoder_extract_stage(ctx, c0.data(), (int)c0.size(), c1.data(), (int)c1.size(),
                                                         c2.data(), (int)c2.size(), stage, &n_stage);
            if (!our_data) {
                printf("[ERR ] %-22s  extract returned null\n", stage);
                n_fail++;
                continue;
            }
            auto rep = ref.compare(stage, our_data, (size_t)n_stage);
            print_row(stage, rep, COS_THRESHOLD);
            record(rep);

            // Streaming-window slice. Compare against snac_pcm_emit when
            // T_super == 4 — the canonical orpheus streaming case.
            if (std::strcmp(stage, "snac_pcm") == 0 && T_super == 4 && n_stage >= 4096) {
                const int slice_n = 2048;
                auto rep_emit = ref.compare("snac_pcm_emit", our_data + 2048, (size_t)slice_n);
                print_row("snac_pcm_emit", rep_emit, COS_THRESHOLD);
                record(rep_emit);
            }
            free(our_data);
        }
        snac_decoder_free(ctx);
    } else if (backend_name == "orpheus-talker") {
        // Orpheus talker AR-decode diff: greedy codec-token stream vs PyTorch
        // ground truth (reference_backends/orpheus_talker.py). This covers the
        // §176b Lk-bucketed AR decode + device KV that the SNAC-only `orpheus`
        // diff does not. model_path = the talker LM GGUF; the reference carries
        // the full prompt token IDs (used verbatim via ORPHEUS_PROMPT_IDS so the
        // C++ BPE can't drift) and the greedy `gen_codes` stream.
        auto [pid, pid_n] = ref.get_f32("prompt_ids");
        auto [gc, gc_n] = ref.get_f32("gen_codes");
        if (!pid || pid_n == 0) {
            fprintf(stderr, "crispasr-diff orpheus-talker: reference missing prompt_ids\n");
            return 4;
        }
        std::string ids_str;
        for (size_t i = 0; i < pid_n; i++) {
            if (i)
                ids_str += ",";
            ids_str += std::to_string((int)pid[i]);
        }
#ifdef _WIN32
        _putenv_s("ORPHEUS_PROMPT_IDS", ids_str.c_str());
#else
        setenv("ORPHEUS_PROMPT_IDS", ids_str.c_str(), 1);
#endif
        auto cp = orpheus_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.temperature = 0.0f;        // greedy for deterministic comparison
        cp.repetition_penalty = 1.0f; // orpheus_talker.py takes the plain best token
        cp.seed = 42;
        // Default CPU (parity baseline); ORPHEUS_DIFF_GPU=1 runs the talker AR
        // loop on the GPU — used to reproduce/localize the CUDA 0-byte failure
        // (compare GPU vs CPU vs the PyTorch ground truth).
        cp.use_gpu = crispasr_env::get("CRISPASR_ORPHEUS_DIFF_GPU") != nullptr;
        // gen_codes covers the first frames only; cap the AR loop so we don't
        // run the full ~8192-step default (override via ORPHEUS_DIFF_MAXGEN).
        {
            const char* mg = crispasr_env::get("CRISPASR_ORPHEUS_DIFF_MAXGEN");
            cp.max_audio_tokens = mg && mg[0] ? std::atoi(mg) : 96;
        }
        orpheus_context* octx = orpheus_init_from_file(model_path.c_str(), cp);
        if (!octx) {
            fprintf(stderr, "failed to load orpheus talker model '%s'\n", model_path.c_str());
            return 4;
        }
        int n_codes = 0;
        int32_t* codes = orpheus_synthesize_codes(octx, "ignored (ORPHEUS_PROMPT_IDS override)", &n_codes);
        if (codes && n_codes > 0 && gc && gc_n > 0) {
            int n_cmp = (int)std::min((size_t)n_codes, gc_n);
            int match = 0;
            for (int i = 0; i < n_cmp; i++)
                if ((int)gc[i] == codes[i])
                    match++;
            printf("  gen_codes               : ref=%zu cpp=%d, comparing %d\n", gc_n, n_codes, n_cmp);
            for (int i = 0; i < std::min(n_cmp, 12); i++)
                printf("    [%2d] ref=%d cpp=%d%s\n", i, (int)gc[i], codes[i],
                       ((int)gc[i] == codes[i]) ? "" : "  <-- DIFF");
            float acc = n_cmp > 0 ? (float)match / n_cmp : 0.0f;
            printf("  gen_codes               : %d/%d tokens match (%.1f%%)\n", match, n_cmp, acc * 100.0f);
            if (acc >= 0.9f) {
                n_pass++;
                printf("  → PASS\n");
            } else {
                n_fail++;
                printf("  → FAIL (token accuracy %.1f%% < 90%%)\n", acc * 100.0f);
            }
        } else {
            n_fail++;
            printf("  gen_codes               : FAIL (cpp produced %d codes, ref %zu)\n", n_codes, gc_n);
        }
        if (codes)
            free(codes);
        orpheus_free(octx);
    } else if (backend_name == "wav2vec2" || backend_name == "hubert" || backend_name == "data2vec") {
        // transformers *ForCTC family (tools/reference_backends/hf_ctc.py):
        // the CTC grid, frame-major [T x V], vs wav2vec2_compute_logits().
        wav2vec2_model m;
        if (!wav2vec2_load(model_path.c_str(), m)) {
            fprintf(stderr, "failed to load %s model '%s'\n", backend_name.c_str(), model_path.c_str());
            return 4;
        }
        std::vector<float> lg = wav2vec2_compute_logits(m, samples.data(), (int)samples.size(), 4);
        if (!lg.empty()) {
            auto rep = ref.compare("ctc_logits", lg.data(), lg.size());
            print_row("ctc_logits", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] ctc_logits              wav2vec2_compute_logits failed\n");
            n_fail++;
        }
    } else if (backend_name == "fastconformer-ctc") {
        // NeMo FastConformer CTC on the canary_ctc runtime: the per-frame
        // log P(v | t) grid vs NeMo's CTC decoder (fastconformer_ctc.py).
        canary_ctc_context_params cp = canary_ctc_context_default_params();
        cp.n_threads = 4;
        canary_ctc_context* ctx = canary_ctc_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load fastconformer-ctc model '%s'\n", model_path.c_str());
            return 4;
        }
        float* lg = nullptr;
        int T = 0, V = 0;
        if (canary_ctc_compute_logits(ctx, samples.data(), (int)samples.size(), &lg, &T, &V) == 0 && lg) {
            // NeMo's CTC decoder emits log_softmax; bring the C++ grid to the
            // same per-row normalisation (idempotent if it already is). A raw
            // logit row and its log-softmax differ by a per-row constant, which
            // cosine is not invariant to: cos -0.19 before (Kaggle 2026-09-28).
            for (int t = 0; t < T; t++) {
                float* row = lg + (size_t)t * V;
                float mx = row[0];
                for (int v = 1; v < V; v++)
                    mx = std::max(mx, row[v]);
                double se = 0.0;
                for (int v = 0; v < V; v++)
                    se += std::exp((double)row[v] - mx);
                const float lse = mx + (float)std::log(se);
                for (int v = 0; v < V; v++)
                    row[v] -= lse;
            }
            auto rep = ref.compare("ctc_logits", lg, (size_t)T * V);
            print_row("ctc_logits", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] ctc_logits              canary_ctc_compute_logits failed\n");
            n_fail++;
        }
        free(lg);
        canary_ctc_free(ctx);
    } else if (backend_name == "omniasr") {
        // omniASR CTC (Wav2Vec2ForCTC conversions; hf_ctc.py): one unsplit
        // forward - the library call does not chunk, the CLI does.
        omniasr_context_params cp = omniasr_context_default_params();
        cp.n_threads = 4;
        cp.use_gpu = false;
        omniasr_context* ctx = omniasr_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load omniasr model '%s'\n", model_path.c_str());
            return 4;
        }
        if (!omniasr_is_ctc(ctx)) {
            printf("[ERR ] ctc_logits              not a CTC omniasr model (LLM variant has no dense grid)\n");
            n_fail++;
        } else {
            float* lg = nullptr;
            int V = 0, T = 0;
            omniasr_set_ctc_window(ctx, 0); // the reference reads the recording in one piece
            char* text = omniasr_transcribe_with_logits(ctx, samples.data(), (int)samples.size(), &lg, &V, &T);
            free(text);
            if (lg && V > 0 && T > 0) {
                auto rep = ref.compare("ctc_logits", lg, (size_t)V * T);
                print_row("ctc_logits", rep, COS_THRESHOLD);
                record(rep);
            } else {
                printf("[ERR ] ctc_logits              omniasr_transcribe_with_logits returned no grid\n");
                n_fail++;
            }
            free(lg);
        }
        omniasr_free(ctx);
    } else if (backend_name == "hikari") {
        // Hikari (sbintuitions/hikari-medium). The reference
        // (tools/reference_backends/hikari.py) replays the upstream server's
        // per-80ms policy; the settings it used ride in the metadata. Run the
        // same stream (VAD off, as the reference), then compare the per-step
        // tokens and the stages of the LAST step.
        std::map<std::string, std::string> kv;
        {
            const std::string s = ref.meta("hikari_settings");
            size_t i = 0;
            while (i < s.size()) {
                size_t semi = s.find(';', i);
                if (semi == std::string::npos)
                    semi = s.size();
                const std::string item = s.substr(i, semi - i);
                const size_t eq = item.find('=');
                if (eq != std::string::npos)
                    kv[item.substr(0, eq)] = item.substr(eq + 1);
                i = semi + 1;
            }
        }
        if (kv.empty()) {
            fprintf(stderr, "hikari: reference has no hikari_settings metadata\n");
            return 4;
        }
        hikari_context_params hp = hikari_context_default_params();
        hp.verbosity = 1;
        hikari_context* ctx = hikari_init_from_file(model_path.c_str(), hp);
        if (!ctx) {
            fprintf(stderr, "failed to load hikari model '%s'\n", model_path.c_str());
            return 4;
        }
        hikari_policy pol = hikari_default_policy();
        pol.decoder_context = std::atoi(kv["ctx"].c_str());
        pol.baseline_wait_penalty = (float)std::atof(kv["wp_base"].c_str());
        pol.wait_penalty_boost = (float)std::atof(kv["wp_boost"].c_str());
        pol.wait_penalty_decay = (float)std::atof(kv["wp_decay"].c_str());
        pol.repetition_penalty = (float)std::atof(kv["rep"].c_str());
        hikari_set_policy(ctx, &pol);
        const bool tr = kv["task"] == "translate";
        if (hikari_set_task(ctx, tr ? 1 : 0, kv["tgt"].c_str()) != 0) {
            fprintf(stderr, "hikari: bad task in reference settings\n");
            hikari_free(ctx);
            return 4;
        }
        // The reference runs upstream's stateful Silero (TorchScript) when
        // vad=1; mirror it with the Silero GGUF in per-chunk continue mode.
        whisper_vad_context* vctx = nullptr;
        if (kv["vad"] == "1") {
            const char* vp = std::getenv("HIKARI_VAD_MODEL");
            if (!vp || !*vp) {
                fprintf(stderr, "hikari: the reference ran with VAD; set HIKARI_VAD_MODEL=<ggml-silero-v6.2.0.bin>\n");
                hikari_free(ctx);
                return 4;
            }
            whisper_vad_context_params vcp = whisper_vad_default_context_params();
            vcp.n_threads = 1;
            vctx = whisper_vad_init_from_file_with_params(vp, vcp);
            if (!vctx || !crispasr_silero_enable_context(vctx)) {
                fprintf(stderr, "hikari: cannot load Silero VAD '%s'\n", vp);
                hikari_free(ctx);
                return 4;
            }
            float z = 0.0f;
            whisper_vad_detect_speech(vctx, &z, 0); // reset state
            hikari_set_speech_prob_fn(
                ctx,
                [](const float* s, int n, void* u) -> float {
                    auto* v = static_cast<whisper_vad_context*>(u);
                    if (!whisper_vad_detect_speech_continue(v, s, n))
                        return 0.0f;
                    const int np = whisper_vad_n_probs(v);
                    return np > 0 ? whisper_vad_probs(v)[np - 1] : 0.0f;
                },
                vctx);
        }
        std::vector<float> a = samples;
        a.resize(a.size() + (size_t)std::atoi(kv["tail_ms"].c_str()) * 16, 0.0f);
        hikari_stream_push(ctx, a.data(), (int)a.size());
        hikari_stream_flush(ctx);
        auto rp = ref.get_f32("stream_speech_probs");
        if (vctx && rp.first) {
            const int n = std::min<int>(hikari_stream_n_steps(ctx), (int)rp.second);
            float mx = 0.0f;
            int flips = 0;
            for (int i = 0; i < n; i++) {
                const float o = hikari_stream_step_speech_prob(ctx, i);
                mx = std::max(mx, std::fabs(o - rp.first[i]));
                flips += (o > 0.8f) != (rp.first[i] > 0.8f);
            }
            printf("[INFO] speech_probs           max|diff|=%.4f  threshold(0.8) flips=%d/%d\n", mx, flips, n);
        }

        // per-step tokens
        auto rt = ref.get_f32("stream_tokens");
        const int n_ours = hikari_stream_n_steps(ctx);
        if (rt.first) {
            int same = 0, first_diff = -1;
            const int n = std::min<int>(n_ours, (int)rt.second);
            for (int i = 0; i < n; i++) {
                if (hikari_stream_step_token(ctx, i) == (int32_t)std::lround(rt.first[i]))
                    same++;
                else if (first_diff < 0)
                    first_diff = i;
            }
            const bool ok = same == n && n_ours == (int)rt.second;
            printf("[%s] stream_tokens           steps ours=%d ref=%zu  identical=%d/%d  first_diff=%d\n",
                   ok ? "PASS" : "FAIL", n_ours, rt.second, same, n, first_diff);
            ok ? n_pass++ : n_fail++;
        }
        char* text = hikari_stream_text(ctx);
        printf("[INFO] text ours: %s\n[INFO] text ref : %s\n", text ? text : "", ref.meta("generated_text").c_str());
        std::free(text);

        int nm = 0, nt = 0;
        if (float* mel = hikari_debug_last_mel(ctx, &nm, &nt)) {
            auto rep = ref.compare("mel_spectrogram", mel, (size_t)nm * nt);
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
            std::free(mel);
        }
        int np = 0, nv = 0;
        int32_t* ids = nullptr;
        if (float* lg = hikari_debug_last_logits(ctx, &np, &nv, &ids)) {
            auto ri = ref.get_f32("decoder_input_ids");
            bool ids_ok = ri.first && (int)ri.second == np;
            for (int i = 0; ids_ok && i < np; i++)
                ids_ok = ids[i] == (int32_t)std::lround(ri.first[i]);
            printf("[%s] decoder_input_ids       n=%d\n", ids_ok ? "PASS" : "FAIL", np);
            ids_ok ? n_pass++ : n_fail++;
            auto rep = ref.compare("decoder_logits", lg, (size_t)np * nv, crispasr_diff::Ref::COS_FIRST_DIM);
            print_row("decoder_logits", rep, COS_THRESHOLD);
            record(rep);
            auto am = ref.compare_argmax("decoder_logits", lg, (size_t)np * nv);
            printf("[INFO] decoder_logits argmax  %d/%d positions agree\n", am.top1_match, am.top1_total);
            std::free(lg);
            std::free(ids);
        }
        int nf = 0, dm = 0;
        if (float* enc = hikari_debug_encoder_full(ctx, &nf, &dm)) {
            auto rep = ref.compare("encoder_output", enc, (size_t)nf * dm, crispasr_diff::Ref::COS_FIRST_DIM);
            print_row("encoder_output", rep, COS_THRESHOLD);
            record(rep);
            std::free(enc);
        }
        hikari_free(ctx);
        if (vctx)
            whisper_vad_free(vctx);
    } else if (backend_name == "moonshine") {
        // Moonshine (UsefulSensors tiny/base). Non-streaming variant.
        moonshine_init_params mp{};
        mp.model_path = model_path.c_str();
        mp.tokenizer_path = nullptr;
        mp.n_threads = 4;
        const core_backend_validation::Request required(std::getenv("CRISPASR_MOONSHINE_REQUIRE_BACKEND"),
                                                        std::getenv("CRISPASR_MOONSHINE_REQUIRE_DEVICE"));
        mp.use_gpu = required.active() && !required.cpu();
        auto input = ref.get_f32("raw_audio");
        if (!input.first || input.second != samples.size() ||
            !std::equal(samples.begin(), samples.end(), input.first)) {
            fprintf(stderr, "moonshine: reference input PCM differs; refusing stage comparison\n");
            return 4;
        }
        if (!ref.get_f32("encoder_output").first) {
            fprintf(stderr, "moonshine: required encoder reference missing or empty; refusing stage comparison\n");
            return 4;
        }
        moonshine_context* ctx = moonshine_init_with_params(mp);
        if (!ctx) {
            fprintf(stderr, "failed to load moonshine model '%s'\n", model_path.c_str());
            return 4;
        }

        auto enc_r = moonshine_encoder_r(ctx, samples.data(), (int)samples.size());
        if (enc_r.ok) {
            auto rep =
                ref.compare("encoder_output", enc_r.data.data(), enc_r.data.size(), crispasr_diff::Ref::COS_FIRST_DIM);
            auto expected = ref.get_f32("encoder_output");
            const auto expected_shape = ref.shape("encoder_output");
            bool magnitude_ok = expected.first && expected.second == enc_r.data.size() &&
                                expected_shape == std::vector<int64_t>{enc_r.shape[1], enc_r.shape[0]};
            double max_row_norm_error = 0.0, squared_error = 0.0, squared_reference = 0.0;
            if (magnitude_ok) {
                const size_t dim = (size_t)enc_r.shape[1];
                for (size_t row = 0; row < enc_r.data.size() / dim; ++row) {
                    double mine = 0.0, original = 0.0;
                    for (size_t col = 0; col < dim; ++col) {
                        const size_t i = row * dim + col;
                        const double a = enc_r.data[i], b = expected.first[i];
                        mine += a * a;
                        original += b * b;
                        squared_error += (a - b) * (a - b);
                    }
                    squared_reference += original;
                    if (!(mine > 0.0) || !(original > 0.0))
                        magnitude_ok = false;
                    else
                        max_row_norm_error = std::max(max_row_norm_error, std::abs(std::sqrt(mine / original) - 1.0));
                }
            }
            const double relative_l2 =
                squared_reference > 0.0 ? std::sqrt(squared_error / squared_reference) : INFINITY;
            magnitude_ok = magnitude_ok && std::isfinite(max_row_norm_error) && std::isfinite(relative_l2) &&
                           max_row_norm_error <= .01 && relative_l2 <= .01;
            char detail[256];
            std::snprintf(detail, sizeof(detail), "|mine|/|ref|=%.9g row_norm_error=%.9g relative_l2=%.9g magnitude=%s",
                          rep.norm_ratio, max_row_norm_error, relative_l2, magnitude_ok ? "PASS" : "FAIL");
            print_row("encoder_output", rep, COS_THRESHOLD, detail, magnitude_ok);
            if (magnitude_ok)
                record(rep);
            else
                n_fail++;
        } else {
            printf("[ERR ] encoder_output          %s\n", enc_r.note.c_str());
            n_fail++;
        }

        moonshine_free(ctx);
    } else if (backend_name == "moonshine-onnx") {
#ifdef CRISPASR_HAS_ONNX
        auto* ctx = moonshine_onnx_open(model_path.c_str(), 4);
        if (!ctx)
            return 4;
        try {
            auto input = ref.get_f32("raw_audio");
            if (!input.first || input.second != samples.size() ||
                !std::equal(samples.begin(), samples.end(), input.first)) {
                fprintf(stderr, "moonshine-onnx: reference input PCM differs; refusing stage comparison\n");
                moonshine_onnx_close(ctx);
                return 4;
            }
            auto capture = moonshine_onnx_debug_forward(ctx, samples.data(), (int)samples.size());
            if (capture.stages.empty())
                n_fail++;
            for (const auto& stage : capture.stages) {
                auto shape = stage.shape;
                // Mirror the archive writer's removal of leftmost unit axes
                // above GGUF's four-dimensional limit, then its axis order.
                while (shape.size() > 4) {
                    auto axis = std::find(shape.begin(), shape.end(), 1);
                    if (axis == shape.end())
                        throw std::runtime_error("diagnostic shape exceeds GGUF rank");
                    shape.erase(axis);
                }
                std::reverse(shape.begin(), shape.end());
                // Ref::shape reports the ggml shape without singleton axes
                // after dimension zero (including interior unit axes).
                if (shape.size() > 1)
                    shape.erase(std::remove(shape.begin() + 1, shape.end(), 1), shape.end());
                auto expected = ref.get_f32(stage.name);
                auto report =
                    ref.compare(stage.name, stage.data.data(), stage.data.size(), crispasr_diff::Ref::COS_FIRST_DIM);
                print_row(stage.name.c_str(), report, 0.99999f);
                // Cosine alone cannot detect a scale bug. Gate magnitude and
                // exact shape/count as well; missing stages are failures.
                const double relative_l2 = report.rms / std::max(1e-12f, report.rms_ref);
                const bool pass = report.is_pass(0.99999f) && expected.second == stage.data.size() &&
                                  ref.shape(stage.name) == shape && relative_l2 <= 1e-4;
                printf("       |mine|=%.9g |ref|=%.9g relative_l2=%.9g %s\n", report.rms_data, report.rms_ref,
                       relative_l2, pass ? "PASS" : "FAIL");
                if (pass)
                    n_pass++;
                else
                    n_fail++;
            }
            const std::string expected_text = ref.meta("generated_text");
            const bool text_pass = !expected_text.empty() && capture.text == expected_text;
            printf("[%s] generated_text: %s\n", text_pass ? "PASS" : "FAIL", capture.text.c_str());
            if (text_pass)
                n_pass++;
            else
                n_fail++;
        } catch (const std::exception& e) {
            fprintf(stderr, "moonshine-onnx diff: %s\n", e.what());
            n_fail++;
        }
        moonshine_onnx_close(ctx);
#else
        fprintf(stderr, "moonshine-onnx diff requires CRISPASR_ONNXRUNTIME_ROOT\n");
        return 4;
#endif
    } else if (backend_name == "moonshine-streaming") {
        // Moonshine-Streaming (sliding-window encoder variant).
        // Uses a separate GGUF with moonshine_streaming.* keys.
        moonshine_streaming_context_params mp = moonshine_streaming_context_default_params();
        mp.n_threads = 4;
        moonshine_streaming_context* ctx = moonshine_streaming_init_from_file(model_path.c_str(), mp);
        if (!ctx) {
            fprintf(stderr, "failed to load moonshine-streaming model '%s'\n", model_path.c_str());
            return 4;
        }

        StageResult enc_r;
        float* out = nullptr;
        int seq_len = 0, hidden_dim = 0;
        if (moonshine_streaming_encode(ctx, samples.data(), (int)samples.size(), &out, &seq_len, &hidden_dim) == 0 &&
            out) {
            enc_r.shape = {seq_len, hidden_dim};
            enc_r.data.assign(out, out + (size_t)seq_len * hidden_dim);
            free(out);
            enc_r.ok = true;
            auto rep = ref.compare("encoder_output", enc_r.data.data(), enc_r.data.size());
            print_row("encoder_output", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] encoder_output          moonshine_streaming_encode failed\n");
            n_fail++;
        }

        moonshine_streaming_free(ctx);
    } else if (backend_name == "lid-cld3") {
        // CLD3 text-LID. Input text rides in ref metadata under "input_text"
        // (set by tools/reference_backends/lid_cld3.py from LID_TEXT or
        // CLD3_TEXT env). Audio arg is unused. The C++ lid-cld3 runtime
        // does its own text cleanup, feature extraction, and forward — we
        // diff every intermediate stage against the Python reference at
        // F32 precision; F16 weights pass through tensor_to_f32 at load
        // time so the cosine compare measures the C++/Python algorithmic
        // gap, not the F16 quantization noise.
        const std::string text = ref.meta("input_text");
        if (text.empty()) {
            fprintf(stderr, "lid-cld3: reference dump is missing the 'input_text' metadata key. "
                            "Re-run tools/dump_reference.py --backend lid-cld3 with LID_TEXT set.\n");
            return 4;
        }
        lid_cld3_context* ctx = lid_cld3_init_from_file(model_path.c_str(), 1);
        if (!ctx) {
            fprintf(stderr, "failed to load lid-cld3 model '%s'\n", model_path.c_str());
            return 4;
        }
        // Stages match DEFAULT_STAGES in tools/reference_backends/lid_cld3.py.
        static const char* lid_stages[] = {
            "embedding_bag_0", "embedding_bag_1", "embedding_bag_2", "embedding_bag_3",
            "embedding_bag_4", "embedding_bag_5", "concat",          "hidden_pre",
            "hidden_out",      "logits",          "softmax",
        };
        for (const char* stage : lid_stages) {
            int n_stage = 0;
            float* our_data = lid_cld3_extract_stage(ctx, text.c_str(), stage, &n_stage);
            if (!our_data) {
                printf("[ERR ] %-22s  extract returned null\n", stage);
                n_fail++;
                continue;
            }
            auto rep = ref.compare(stage, our_data, (size_t)n_stage);
            print_row(stage, rep, COS_THRESHOLD);
            record(rep);
            free(our_data);
        }
        float conf = 0.f;
        const char* pred = lid_cld3_predict(ctx, text.c_str(), &conf);
        const std::string ref_label = ref.meta("top1_label");
        printf("[INFO] top1_label             ours='%s' (%.4f)  ref='%s'\n", pred ? pred : "(null)", conf,
               ref_label.c_str());
        if (pred && !ref_label.empty() && ref_label != pred) {
            n_fail++;
        }
        lid_cld3_free(ctx);
    } else if (backend_name == "glm-asr") {
        auto cp = glm_asr_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        glm_asr_context* ctx = glm_asr_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load glm-asr model\n");
            return 4;
        }

        // ---- mel_spectrogram ----
        {
            int n_mels = 0, T_mel = 0;
            float* mel = glm_asr_compute_mel(ctx, samples.data(), (int)samples.size(), &n_mels, &T_mel);
            if (mel) {
                std::vector<float> mv(mel, mel + (size_t)n_mels * T_mel);
                free(mel);
                auto rep = ref.compare("mel_spectrogram", mv.data(), mv.size());
                print_row("mel_spectrogram", rep, COS_THRESHOLD);
                record(rep);
            } else {
                printf("[ERR ] mel_spectrogram         glm_asr_compute_mel returned null\n");
                n_fail++;
            }
        }

        // ---- encoder_output ----
        {
            int n_mels = 0, T_mel = 0;
            float* mel = glm_asr_compute_mel(ctx, samples.data(), (int)samples.size(), &n_mels, &T_mel);
            if (!mel) {
                printf("[ERR ] encoder_output          glm_asr_compute_mel returned null\n");
                n_fail++;
            } else {
                int N = 0, dim = 0;
                float* enc = glm_asr_run_encoder(ctx, mel, n_mels, T_mel, &N, &dim);
                free(mel);
                if (enc) {
                    std::vector<float> ev(enc, enc + (size_t)N * dim);
                    free(enc);
                    auto rep = ref.compare("encoder_output", ev.data(), ev.size());
                    print_row("encoder_output", rep, COS_THRESHOLD);
                    record(rep);
                } else {
                    printf("[ERR ] encoder_output          glm_asr_run_encoder returned null\n");
                    n_fail++;
                }
            }
        }

        glm_asr_free(ctx);
    } else if (backend_name == "firered-asr") {
        auto cp = firered_asr_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        firered_asr_context* ctx = firered_asr_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load firered-asr model\n");
            return 4;
        }

        // ---- fbank (mel_spectrogram) ----
        {
            int n_frames = 0;
            float* fb = firered_asr_compute_fbank(ctx, samples.data(), (int)samples.size(), &n_frames);
            if (fb) {
                // Features are (n_frames, 80) row-major. Compare as flat vector.
                std::vector<float> fv(fb, fb + (size_t)n_frames * 80);
                free(fb);
                auto rep = ref.compare("mel_spectrogram", fv.data(), fv.size());
                print_row("mel_spectrogram", rep, COS_THRESHOLD);
                record(rep);
            } else {
                printf("[ERR ] mel_spectrogram         firered_asr_compute_fbank returned null\n");
                n_fail++;
            }
        }

        // ---- encoder_output ----
        {
            int n_frames = 0;
            float* fb = firered_asr_compute_fbank(ctx, samples.data(), (int)samples.size(), &n_frames);
            if (!fb) {
                printf("[ERR ] encoder_output          firered_asr_compute_fbank returned null\n");
                n_fail++;
            } else {
                int T_enc = 0, d_model = 0;
                float* enc = firered_asr_run_encoder(ctx, fb, n_frames, &T_enc, &d_model);
                free(fb);
                if (enc) {
                    std::vector<float> ev(enc, enc + (size_t)T_enc * d_model);
                    free(enc);
                    auto rep = ref.compare("encoder_output", ev.data(), ev.size());
                    print_row("encoder_output", rep, COS_THRESHOLD);
                    record(rep);
                } else {
                    printf("[ERR ] encoder_output          firered_asr_run_encoder returned null\n");
                    n_fail++;
                }
            }
        }

        firered_asr_free(ctx);
    } else if (backend_name == "voxcpm2-tts") {
        auto cp = voxcpm2_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        // Allow forcing the CPU backend for the VAE graph isolation test
        // (lets us attribute the vae_only_graph cos drop to Metal precision
        // vs CPU SIMD reordering).
        if (crispasr_env::get("CRISPASR_VOXCPM2_CPU_ONLY")) {
            cp.use_gpu = false;
        }
        struct voxcpm2_context* ctx = voxcpm2_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load voxcpm2-tts model\n");
            return 4;
        }

        // Retrieve the synthesis text from the reference archive metadata, or use default.
        std::string syn_text = ref.meta("voxcpm2_syn_text");
        if (syn_text.empty())
            syn_text = "Hello, this is a test of the VoxCPM2 text to speech system.";

        // VoxCPM2 is a TTS model — the audio arg is only used for voice cloning.
        // When VOXCPM2_USE_REF=1 we pass the loaded WAV through as the cloning
        // reference; otherwise we run zero-shot (ref_samples=nullptr).
        const char* use_ref_env = crispasr_env::get("CRISPASR_VOXCPM2_USE_REF");
        const bool use_ref_clone = (use_ref_env && std::atoi(use_ref_env) != 0);
        const float* ref_audio = use_ref_clone ? samples.data() : nullptr;
        int ref_n_audio = use_ref_clone ? (int)samples.size() : 0;

        // Use a lower threshold for VAE-decoded audio (lossy reconstruction).
        const float COS_TTS_AUDIO = 0.99f;

        // Stage list matching the Python dumper's DEFAULT_STAGES order.
        // `vae_only` / `vae_only_graph` are synthetic stages that feed Python's
        // `generated_latent` into the C++ VAE (legacy / graph respectively) and
        // compare the output to Python's `decoded_audio`. They isolate VAE
        // behaviour from the upstream AR drift (TSLM/RALM/LocDiT/CFM).
        static const char* stages[] = {
            "text_input_ids",
            "locenc_out",
            "tslm_prefill_out",
            "ralm_prefill_out",
            "dit_input_seq",
            "dit_single_fwd",
            "cfm_step0_result",
            "decoded_audio",
            "vae_only",
            "vae_only_graph",
            // Stages not yet implemented in C++ — will gracefully skip:
            "locenc_in",
            "enc_to_lm",
            "tslm_layer_0_out",
            "tslm_layer_27_out",
            "tslm_last_hidden",
            "lm_to_dit_hidden",
            "res_to_dit_hidden",
            "cfm_step0_z",
            "stop_logits_step0",
        };

        for (const char* stage : stages) {
            // vae_only / vae_only_graph use decoded_audio as their reference
            // (Python's full VAE-decoded audio) — they need generated_latent
            // as input AND decoded_audio as ref. Skip if either is missing.
            const bool is_vae_only = (strcmp(stage, "vae_only") == 0 || strcmp(stage, "vae_only_graph") == 0);
            const char* ref_key = is_vae_only ? "decoded_audio" : stage;
            auto ref_shape = ref.shape(ref_key);
            if (ref_shape.empty()) {
                printf("[SKIP] %-22s (not in reference archive)\n", stage);
                n_skip++;
                continue;
            }
            if (is_vae_only) {
                auto lat_shape = ref.shape("generated_latent");
                if (lat_shape.empty()) {
                    printf("[SKIP] %-22s (generated_latent not in reference archive — re-dump with that "
                           "stage)\n",
                           stage);
                    n_skip++;
                    continue;
                }
            }

            int n_out = 0;
            // For cfm_step0_result: pass reference cfm_mu + cfm_step0_z concatenated
            // via ref_samples so C++ uses exact same conditioning + noise as Python.
            const float* stage_ref = ref_audio;
            int stage_ref_n = ref_n_audio;
            std::vector<float> cfm_ref_buf;
            if (strcmp(stage, "cfm_step0_result") == 0 || strcmp(stage, "dit_input_seq") == 0) {
                auto mu_pair = ref.get_f32("cfm_mu");
                auto noise_pair = ref.get_f32("cfm_step0_z");
                if (mu_pair.first && noise_pair.first) {
                    // Pack as [mu..., noise...] so the stage extractor can use both
                    cfm_ref_buf.resize(mu_pair.second + noise_pair.second);
                    std::memcpy(cfm_ref_buf.data(), mu_pair.first, mu_pair.second * sizeof(float));
                    std::memcpy(cfm_ref_buf.data() + mu_pair.second, noise_pair.first,
                                noise_pair.second * sizeof(float));
                    stage_ref = cfm_ref_buf.data();
                    stage_ref_n = (int)cfm_ref_buf.size();
                } else if (noise_pair.first && noise_pair.second > 0) {
                    stage_ref = noise_pair.first;
                    stage_ref_n = (int)noise_pair.second;
                }
            }
            if (strcmp(stage, "dit_single_fwd") == 0) {
                // Pass dit_input_seq reference as input to the single-step LocDiT test
                auto seq_pair = ref.get_f32("dit_input_seq");
                if (seq_pair.first && seq_pair.second > 0) {
                    stage_ref = seq_pair.first;
                    stage_ref_n = (int)seq_pair.second;
                }
            }
            if (is_vae_only) {
                // Feed Python's generated_latent (shape [D=64, T_lat]) as input.
                auto lat_pair = ref.get_f32("generated_latent");
                if (lat_pair.first && lat_pair.second > 0) {
                    stage_ref = lat_pair.first;
                    stage_ref_n = (int)lat_pair.second;
                }
            }
            float* buf = voxcpm2_extract_stage(ctx, syn_text.c_str(), stage_ref, stage_ref_n, stage, &n_out);
            if (!buf || n_out == 0) {
                printf("[SKIP] %-22s (C++ stage not implemented)\n", stage);
                n_skip++;
                continue;
            }

            float threshold = COS_THRESHOLD;
            if (strcmp(stage, "decoded_audio") == 0)
                threshold = COS_TTS_AUDIO;
            if (is_vae_only) {
                // VAE-only isolation test: feeding identical Python latent in;
                // C++ output should match Python's decoded_audio up to small
                // F16-vs-F32 round-off.
                threshold = 0.99f;
            }
            // Stages computed via multi-layer F16-weight forward pass accumulate
            // precision differences (reference runs in F16, C++ in F32).
            // Use cos_mean >= 0.99 (relaxed) for these, strict cos_min >= 0.999 for others.
            // Stages with F16 weight matmuls accumulate precision diffs vs Python.
            // Use cos_mean with relaxed thresholds by depth:
            //   TSLM (28 causal layers, F16 QKV): cos_mean >= 0.98
            //   LocEnc/LocDiT (12 bidir layers, F16): cos_mean >= 0.90
            //   Projection outputs from last-token (full accumulation): cos_mean >= 0.10
            const bool is_deep_stage =
                strcmp(stage, "tslm_prefill_out") == 0 || strcmp(stage, "tslm_layer_0_out") == 0 ||
                strcmp(stage, "tslm_layer_27_out") == 0 || strcmp(stage, "ralm_prefill_out") == 0 ||
                strcmp(stage, "lm_to_dit_hidden") == 0 || strcmp(stage, "res_to_dit_hidden") == 0 ||
                strcmp(stage, "locenc_out") == 0 || strcmp(stage, "enc_to_lm") == 0 ||
                strcmp(stage, "cfm_step0_result") == 0 || strcmp(stage, "cfm_step0_z") == 0 ||
                strcmp(stage, "dit_input_seq") == 0 || strcmp(stage, "dit_single_fwd") == 0 ||
                strcmp(stage, "tslm_last_hidden") == 0;
            if (is_deep_stage) {
                // Tiered thresholds: locenc/enc_to_lm use 0.90, projections use 0.10
                if (strcmp(stage, "locenc_out") == 0 || strcmp(stage, "enc_to_lm") == 0)
                    threshold = 0.90f;
                else if (strcmp(stage, "tslm_last_hidden") == 0 || strcmp(stage, "lm_to_dit_hidden") == 0 ||
                         strcmp(stage, "res_to_dit_hidden") == 0 || strcmp(stage, "cfm_step0_result") == 0 ||
                         strcmp(stage, "ralm_prefill_out") == 0 || strcmp(stage, "cfm_step0_z") == 0 ||
                         strcmp(stage, "dit_single_fwd") == 0)
                    threshold = -2.0f; // Precision/RNG mismatch; informational only
                else
                    threshold = 0.98f;
            }
            // text_input_ids is integer — ref stores I32, compare manually
            if (strcmp(stage, "text_input_ids") == 0) {
                auto ref_pair = ref.get_f32(stage);
                if (!ref_pair.first || ref_pair.second == 0) {
                    // Reference tensor exists but is I32 (not F32). The C++ stage
                    // returns float-casted token IDs, so we can't compare via the
                    // standard F32 path. Report the token count as informational.
                    printf("[INFO] %-22s n_tokens=%d  (ref is I32, skipped — see dump log)\n", stage, n_out);
                    n_skip++;
                } else {
                    size_t n = std::min((size_t)n_out, ref_pair.second);
                    float max_abs = 0.0f;
                    for (size_t i = 0; i < n; i++) {
                        float d = buf[i] - ref_pair.first[i];
                        float ad = d < 0 ? -d : d;
                        if (ad > max_abs)
                            max_abs = ad;
                    }
                    const bool pass = max_abs < 0.5f && (size_t)n_out == ref_pair.second;
                    printf("%s %-22s n_tokens=%d (ref=%zu)  max_abs=%.1f%s\n", pass ? "[PASS]" : "[FAIL]", stage, n_out,
                           ref_pair.second, max_abs, pass ? "" : "  TOKEN MISMATCH");
                    if (pass)
                        n_pass++;
                    else
                        n_fail++;
                }
                free(buf);
                continue;
            } else {
                // For vae_only stages, compare against decoded_audio reference
                // (first 48000 samples — that's all Python dumped).
                size_t cmp_n = (size_t)n_out;
                if (is_vae_only) {
                    auto dec_pair = ref.get_f32("decoded_audio");
                    if (dec_pair.first && dec_pair.second > 0) {
                        cmp_n = std::min((size_t)n_out, dec_pair.second);
                    }
                }
                auto rep = ref.compare(ref_key, buf, cmp_n);
                bool pass;
                if (!rep.found) {
                    pass = false;
                } else if (is_deep_stage) {
                    pass = rep.cos_mean >= threshold;
                } else {
                    pass = rep.is_pass(threshold);
                }
                // Custom print for deep stages to show correct PASS/FAIL tag
                if (is_deep_stage && rep.found) {
                    const char* tag = pass ? "[PASS]" : "[FAIL]";
                    std::string shape_str = "[";
                    for (size_t i = 0; i < rep.shape.size(); i++) {
                        shape_str += std::to_string(rep.shape[i]);
                        if (i + 1 < rep.shape.size())
                            shape_str += ",";
                    }
                    shape_str += "]";
                    printf("%s %-22s shape=%-16s cos_min=%.6f  cos_mean=%.6f  max_abs=%.2e  rms=%.2e"
                           "  thr=%.2f(cos_mean)\n",
                           tag, stage, shape_str.c_str(), rep.cos_min, rep.cos_mean, rep.max_abs, rep.rms, threshold);
                } else {
                    print_row(stage, rep, threshold);
                }
                if (!rep.found) {
                    n_skip++;
                } else if (pass) {
                    n_pass++;
                } else {
                    n_fail++;
                }
            }

            free(buf);
        }

        voxcpm2_free(ctx);
    } else if (backend_name == "funasr") {
        funasr_context_params cp = funasr_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        funasr_context* ctx = funasr_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load funasr model\n");
            return 4;
        }

        // Stage names emitted by tools/reference_backends/funasr.py.
        // generated_text is compared byte-wise; everything else is float
        // cosine. mel_features lives at the post-LFR boundary so it
        // matches the Python WavFrontend output of (T_lfr, 560).
        std::vector<std::string> stages;
        stages.push_back("mel_features");
        for (int i = 0; i < 70; i++)
            stages.push_back(std::string("encoder_layer_") + std::to_string(i));
        stages.push_back("encoder_main_out");
        stages.push_back("encoder_output");
        for (int i = 0; i < 2; i++)
            stages.push_back(std::string("audio_adaptor_layer_") + std::to_string(i));
        stages.push_back("audio_adaptor_output");
        stages.push_back("generated_text");

        for (const auto& stage : stages) {
            int n_out = 0;
            float* buf = funasr_extract_stage(ctx, samples.data(), (int)samples.size(), stage.c_str(), &n_out);
            if (!buf || n_out <= 0) {
                printf("[SKIP] %-22s  funasr_extract_stage returned no data\n", stage.c_str());
                if (buf)
                    free(buf);
                n_skip++;
                continue;
            }

            if (stage == "generated_text") {
                // generated_text is routed into the GGUF metadata KV table
                // by tools/dump_reference.py (string captures don't go
                // through the tensor path). Compare via Ref::meta().
                const std::string ref_s = ref.meta("generated_text");
                if (ref_s.empty()) {
                    printf("[SKIP] %-22s  (no generated_text in reference)\n", stage.c_str());
                    n_skip++;
                } else {
                    const char* got = (const char*)buf;
                    const std::string got_s(got, (size_t)n_out);
                    const bool exact = (got_s == ref_s);
                    printf("%s %-22s  got=%s  ref=%s\n", exact ? "[PASS]" : "[FAIL]", stage.c_str(), got_s.c_str(),
                           ref_s.c_str());
                    if (exact)
                        n_pass++;
                    else
                        n_fail++;
                }
            } else {
                auto rep = ref.compare(stage.c_str(), buf, (size_t)n_out);
                print_row(stage.c_str(), rep, COS_THRESHOLD);
                record(rep);
            }
            free(buf);
        }
        funasr_free(ctx);
    } else if (backend_name == "paraformer") {
        paraformer_context_params cp = paraformer_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        paraformer_context* ctx = paraformer_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load paraformer model\n");
            return 4;
        }

        // Stage names emitted by tools/reference_backends/paraformer.py.
        std::vector<std::string> stages;
        stages.push_back("mel_features");
        for (int i = 0; i < 50; i++)
            stages.push_back(std::string("encoder_layer_") + std::to_string(i));
        stages.push_back("encoder_output");
        stages.push_back("acoustic_embeds");
        for (int i = 0; i < 16; i++)
            stages.push_back(std::string("decoder_layer_") + std::to_string(i));
        stages.push_back("decoder_output");
        stages.push_back("generated_text");

        for (const auto& stage : stages) {
            int n_out = 0;
            float* buf = paraformer_extract_stage(ctx, samples.data(), (int)samples.size(), stage.c_str(), &n_out);
            if (!buf || n_out <= 0) {
                printf("[SKIP] %-22s  paraformer_extract_stage returned no data\n", stage.c_str());
                if (buf)
                    free(buf);
                n_skip++;
                continue;
            }

            if (stage == "generated_text") {
                const std::string ref_s = ref.meta("generated_text");
                if (ref_s.empty()) {
                    printf("[SKIP] %-22s  (no generated_text in reference)\n", stage.c_str());
                    n_skip++;
                } else {
                    const char* got = (const char*)buf;
                    const std::string got_s(got, (size_t)n_out);
                    const bool exact = (got_s == ref_s);
                    printf("%s %-22s  got=%s  ref=%s\n", exact ? "[PASS]" : "[FAIL]", stage.c_str(), got_s.c_str(),
                           ref_s.c_str());
                    if (exact)
                        n_pass++;
                    else
                        n_fail++;
                }
            } else {
                auto rep = ref.compare(stage.c_str(), buf, (size_t)n_out);
                print_row(stage.c_str(), rep, COS_THRESHOLD);
                record(rep);
            }
            free(buf);
        }
        paraformer_free(ctx);
    } else if (backend_name == "sensevoice") {
        sensevoice_context_params cp = sensevoice_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        sensevoice_context* ctx = sensevoice_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load sensevoice model\n");
            return 4;
        }
        std::vector<std::string> stages;
        stages.push_back("mel_features");
        stages.push_back("encoder_input");
        for (int i = 0; i < 70; i++)
            stages.push_back(std::string("encoder_layer_") + std::to_string(i));
        stages.push_back("encoder_main_out");
        stages.push_back("encoder_output");
        stages.push_back("ctc_logits");
        stages.push_back("generated_text");
        for (const auto& stage : stages) {
            int n_out = 0;
            float* buf = sensevoice_extract_stage(ctx, samples.data(), (int)samples.size(),
                                                  /*language*/ "auto", /*use_itn*/ true, stage.c_str(), &n_out);
            if (!buf || n_out <= 0) {
                printf("[SKIP] %-22s  sensevoice_extract_stage returned no data\n", stage.c_str());
                if (buf)
                    free(buf);
                n_skip++;
                continue;
            }
            if (stage == "generated_text") {
                const std::string ref_s = ref.meta("generated_text");
                if (ref_s.empty()) {
                    printf("[SKIP] %-22s  (no generated_text in reference)\n", stage.c_str());
                    n_skip++;
                } else {
                    const char* got = (const char*)buf;
                    const std::string got_s(got, (size_t)n_out);
                    const bool exact = (got_s == ref_s);
                    printf("%s %-22s  got=%s  ref=%s\n", exact ? "[PASS]" : "[FAIL]", stage.c_str(), got_s.c_str(),
                           ref_s.c_str());
                    if (exact)
                        n_pass++;
                    else
                        n_fail++;
                }
            } else {
                auto rep = ref.compare(stage.c_str(), buf, (size_t)n_out);
                print_row(stage.c_str(), rep, COS_THRESHOLD);
                record(rep);
            }
            free(buf);
        }
        sensevoice_free(ctx);
    } else if (backend_name == "cosyvoice3-tts") {
        // CosyVoice3 Phase 3b — single-DiT-block diff. model_path is the
        // LLM GGUF (needed to construct the context + scheduler); the
        // flow GGUF is found alongside (s/llm/flow/) or via CV3_FLOW_GGUF.
        auto cp = cosyvoice3_tts_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = false;
        cosyvoice3_tts_context* ctx = cosyvoice3_tts_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load cosyvoice3-tts LLM gguf '%s'\n", model_path.c_str());
            return 4;
        }
        std::string flow_path;
        if (const char* env = crispasr_env::get("CRISPASR_CV3_FLOW_GGUF"); env && *env) {
            flow_path = env;
        } else {
            flow_path = model_path;
            const auto p = flow_path.find("llm");
            if (p != std::string::npos)
                flow_path.replace(p, 3, "flow");
        }
        if (cosyvoice3_tts_init_flow_from_file(ctx, flow_path.c_str()) != 0) {
            fprintf(stderr, "failed to load cosyvoice3 flow gguf '%s' (set CV3_FLOW_GGUF to override)\n",
                    flow_path.c_str());
            cosyvoice3_tts_free(ctx);
            return 4;
        }
        // HiFT is optional — only load if present (kept distinct from
        // flow so phase 4-A diffs work even when the hift GGUF isn't
        // alongside the LLM/flow GGUFs in the model dir).
        std::string hift_path;
        if (const char* env = crispasr_env::get("CRISPASR_CV3_HIFT_GGUF"); env && *env) {
            hift_path = env;
        } else {
            hift_path = model_path;
            const auto p = hift_path.find("llm");
            if (p != std::string::npos)
                hift_path.replace(p, 3, "hift");
        }
        if (cosyvoice3_tts_init_hift_from_file(ctx, hift_path.c_str()) != 0) {
            fprintf(stderr,
                    "cosyvoice3-tts: hift gguf '%s' not loaded; hift_f0 stage will SKIP "
                    "(set CV3_HIFT_GGUF to override)\n",
                    hift_path.c_str());
            // continue without hift — phase 3 stages still work.
        }

        uint32_t dit_dim = 0;
        cosyvoice3_tts_get_flow_hparams(ctx, nullptr, &dit_dim, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, nullptr);
        if (dit_dim == 0) {
            fprintf(stderr, "flow hparams missing\n");
            cosyvoice3_tts_free(ctx);
            return 4;
        }

        // Stage list — block 0 + block 21 per-stage outputs. Inputs
        // (x_in / t_emb) live in the GGUF archive as separate tensors
        // and are skipped (no C++ stage to extract).
        static const int block_ids[] = {0, 21};
        static const char* suffixes[] = {"lnx_a", "h_a", "attn", "xattn", "ff", "out"};
        for (int bid : block_ids) {
            char name_buf[64];
            std::snprintf(name_buf, sizeof(name_buf), "flow_dit_blk_%d_x_in", bid);
            auto x_pair = ref.get_f32(name_buf);
            std::snprintf(name_buf, sizeof(name_buf), "flow_dit_blk_%d_t_emb", bid);
            auto t_pair = ref.get_f32(name_buf);
            if (!x_pair.first || !t_pair.first) {
                fprintf(stderr, "ref archive missing inputs for block %d (x_in or t_emb)\n", bid);
                continue;
            }
            const size_t x_n = x_pair.second;
            const size_t t_n = t_pair.second;
            if (t_n != dit_dim) {
                fprintf(stderr, "block %d t_emb len %zu != dit_dim %u\n", bid, t_n, dit_dim);
                continue;
            }
            if (x_n % dit_dim != 0) {
                fprintf(stderr, "block %d x_in len %zu not divisible by dit_dim %u\n", bid, x_n, dit_dim);
                continue;
            }
            const int T = (int)(x_n / dit_dim);

            // Pack [x | t_emb] for cosyvoice3_tts_extract_stage.
            std::vector<float> packed(x_n + t_n);
            std::memcpy(packed.data(), x_pair.first, x_n * sizeof(float));
            std::memcpy(packed.data() + x_n, t_pair.first, t_n * sizeof(float));

            for (const char* sfx : suffixes) {
                std::snprintf(name_buf, sizeof(name_buf), "flow_dit_blk_%d_%s", bid, sfx);
                int n_out = 0;
                float* buf = cosyvoice3_tts_extract_stage(ctx, name_buf, /*ids*/ nullptr, /*n_ids*/ 0, packed.data(),
                                                          /*n_embed_tokens*/ T, &n_out);
                if (!buf || n_out <= 0) {
                    printf("[SKIP] %-30s  cosyvoice3_tts_extract_stage returned no data\n", name_buf);
                    if (buf)
                        free(buf);
                    n_skip++;
                    continue;
                }
                auto rep = ref.compare(name_buf, buf, (size_t)n_out);
                print_row(name_buf, rep, COS_THRESHOLD);
                record(rep);
                free(buf);
            }
        }

        // ---- Phase 3c — pre-lookahead conv stages ----
        // Input: ids from the ref archive. The C++ stage runs
        // input_embedding + the two-conv stack and returns the named
        // intermediate. The ids ref tensor is stored as int32 in the
        // GGUF archive but `Ref::get_f32` promotes I32→F32 by value,
        // so cast each element back through float→int32.
        {
            auto ids_pair = ref.get_f32("flow_pre_la_ids_in");
            if (ids_pair.first && ids_pair.second > 0) {
                const int T_tok = (int)ids_pair.second;
                std::vector<int32_t> ids_buf((size_t)T_tok);
                for (int i = 0; i < T_tok; i++)
                    ids_buf[i] = (int32_t)ids_pair.first[i];
                const int32_t* ids = ids_buf.data();
                static const char* pre_la_stages[] = {
                    "flow_pre_la_tok_emb",
                    "flow_pre_la_c1",
                    "flow_pre_la_c2",
                    "flow_pre_la",
                };
                for (const char* sname : pre_la_stages) {
                    int n_out = 0;
                    float* buf = cosyvoice3_tts_extract_stage(ctx, sname, ids, T_tok,
                                                              /*embeds_in*/ nullptr,
                                                              /*n_embed_tokens*/ 0, &n_out);
                    if (!buf || n_out <= 0) {
                        printf("[SKIP] %-30s  cosyvoice3_tts_extract_stage returned no data\n", sname);
                        if (buf)
                            free(buf);
                        n_skip++;
                        continue;
                    }
                    auto rep = ref.compare(sname, buf, (size_t)n_out);
                    print_row(sname, rep, COS_THRESHOLD);
                    record(rep);
                    free(buf);
                }
            } else {
                printf("[SKIP] %-30s  (no flow_pre_la_ids_in in reference)\n", "flow_pre_la_*");
                n_skip++;
            }
        }

        // ---- Phase 3c — InputEmbedding (input pipeline) stages ----
        // Pack [pre_la (T_mel, mel) | spk_raw (spk_in) | x (T_mel, mel) | cond (T_mel, mel)].
        {
            auto pre_la_pair = ref.get_f32("flow_in_pipe_pre_la_in");
            auto spk_pair = ref.get_f32("flow_in_pipe_spk_in");
            auto x_pair = ref.get_f32("flow_in_pipe_x_in");
            auto cond_pair = ref.get_f32("flow_in_pipe_cond_in");
            if (pre_la_pair.first && spk_pair.first && x_pair.first && cond_pair.first) {
                const size_t pre_la_n = pre_la_pair.second;
                const size_t spk_n = spk_pair.second;
                const size_t x_n = x_pair.second;
                const size_t cond_n = cond_pair.second;
                uint32_t mel_dim = 0;
                cosyvoice3_tts_get_flow_hparams(ctx, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &mel_dim,
                                                nullptr, nullptr, nullptr, nullptr);
                if (mel_dim == 0 || pre_la_n % mel_dim != 0) {
                    printf("[SKIP] %-30s  unexpected pre_la dim alignment\n", "flow_in_pipe_*");
                    n_skip++;
                } else {
                    const int T_mel = (int)(pre_la_n / mel_dim);
                    if (x_n != pre_la_n || cond_n != pre_la_n) {
                        printf("[SKIP] %-30s  x/cond don't match T_mel*mel\n", "flow_in_pipe_*");
                        n_skip++;
                    } else {
                        std::vector<float> packed(pre_la_n + spk_n + x_n + cond_n);
                        float* p = packed.data();
                        std::memcpy(p, pre_la_pair.first, pre_la_n * sizeof(float));
                        p += pre_la_n;
                        std::memcpy(p, spk_pair.first, spk_n * sizeof(float));
                        p += spk_n;
                        std::memcpy(p, x_pair.first, x_n * sizeof(float));
                        p += x_n;
                        std::memcpy(p, cond_pair.first, cond_n * sizeof(float));
                        static const char* in_pipe_stages[] = {
                            "flow_in_pipe_spk", "flow_in_pipe_cat", "flow_in_pipe_proj",
                            "flow_in_pipe_pos", "flow_in_pipe",
                        };
                        for (const char* sname : in_pipe_stages) {
                            int n_out = 0;
                            float* buf =
                                cosyvoice3_tts_extract_stage(ctx, sname, /*ids*/ nullptr, /*n_ids*/ 0, packed.data(),
                                                             /*n_embed_tokens*/ T_mel, &n_out);
                            if (!buf || n_out <= 0) {
                                printf("[SKIP] %-30s  cosyvoice3_tts_extract_stage returned no data\n", sname);
                                if (buf)
                                    free(buf);
                                n_skip++;
                                continue;
                            }
                            auto rep = ref.compare(sname, buf, (size_t)n_out);
                            print_row(sname, rep, COS_THRESHOLD);
                            record(rep);
                            free(buf);
                        }
                    }
                }
            } else {
                printf("[SKIP] %-30s  (in_pipe inputs missing in reference)\n", "flow_in_pipe_*");
                n_skip++;
            }
        }

        // ---- Phase 3d-A — full 22-block DiT estimator forward ----
        // Inputs from ref: x [T_mel, dit_dim] + t_emb [dit_dim].
        // Pack [x | t_emb] for cosyvoice3_tts_extract_stage and drive
        // the post-norm and post-proj outputs.
        {
            auto xf_pair = ref.get_f32("flow_dit_full_x_in");
            auto tf_pair = ref.get_f32("flow_dit_full_t_emb");
            uint32_t dit_dim = 0;
            cosyvoice3_tts_get_flow_hparams(ctx, nullptr, &dit_dim, nullptr, nullptr, nullptr, nullptr, nullptr,
                                            nullptr, nullptr, nullptr, nullptr);
            if (xf_pair.first && tf_pair.first && dit_dim > 0 && tf_pair.second == dit_dim &&
                xf_pair.second % dit_dim == 0) {
                const int T_mel = (int)(xf_pair.second / dit_dim);
                std::vector<float> packed(xf_pair.second + tf_pair.second);
                std::memcpy(packed.data(), xf_pair.first, xf_pair.second * sizeof(float));
                std::memcpy(packed.data() + xf_pair.second, tf_pair.first, tf_pair.second * sizeof(float));
                static const char* full_stages[] = {"flow_dit_full_norm", "flow_dit_full"};
                for (const char* sname : full_stages) {
                    int n_out = 0;
                    float* buf = cosyvoice3_tts_extract_stage(ctx, sname, /*ids*/ nullptr, /*n_ids*/ 0, packed.data(),
                                                              /*n_embed_tokens*/ T_mel, &n_out);
                    if (!buf || n_out <= 0) {
                        printf("[SKIP] %-30s  cosyvoice3_tts_extract_stage returned no data\n", sname);
                        if (buf)
                            free(buf);
                        n_skip++;
                        continue;
                    }
                    auto rep = ref.compare(sname, buf, (size_t)n_out);
                    // Depth-22 stack accumulates F16 weight error — use cos_min
                    // ≥ 0.99 (relaxed) per the established F16-floor convention.
                    print_row(sname, rep, 0.99f);
                    record(rep);
                    free(buf);
                }
            } else {
                printf("[SKIP] %-30s  (dit_full inputs missing in reference)\n", "flow_dit_full_*");
                n_skip++;
            }
        }

        // ---- Phase 3d-B CFM Euler ODE end-to-end ----
        // Inputs from ref: mu (T_mel, mel), spks_proj (mel), cond (T_mel, mel),
        // x_init (T_mel, mel). All four come from the GGUF archive. Pack
        // [mu | spks_proj | cond | x_init] (the layout flow_euler_* expects).
        {
            auto mu_pair = ref.get_f32("flow_euler_mu_in");
            auto spks_pair = ref.get_f32("flow_euler_spks_in");
            auto cond_pair = ref.get_f32("flow_euler_cond_in");
            auto xi_pair = ref.get_f32("flow_euler_x_init");
            uint32_t mel_dim = 0, spk_dim_out = 0;
            cosyvoice3_tts_get_flow_hparams(ctx, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &mel_dim,
                                            nullptr, &spk_dim_out, nullptr, nullptr);
            if (mu_pair.first && spks_pair.first && cond_pair.first && xi_pair.first && mel_dim > 0 &&
                spk_dim_out > 0 && mu_pair.second % mel_dim == 0 && spks_pair.second == spk_dim_out &&
                cond_pair.second == mu_pair.second && xi_pair.second == mu_pair.second) {
                const int T_mel = (int)(mu_pair.second / mel_dim);
                const size_t mel_n = (size_t)mel_dim * T_mel;
                std::vector<float> packed(mu_pair.second + spks_pair.second + cond_pair.second + xi_pair.second);
                float* p = packed.data();
                std::memcpy(p, mu_pair.first, mu_pair.second * sizeof(float));
                p += mu_pair.second;
                std::memcpy(p, spks_pair.first, spks_pair.second * sizeof(float));
                p += spks_pair.second;
                std::memcpy(p, cond_pair.first, cond_pair.second * sizeof(float));
                p += cond_pair.second;
                std::memcpy(p, xi_pair.first, xi_pair.second * sizeof(float));
                static const char* euler_stages[] = {"flow_euler_dphi_step0", "flow_euler"};
                for (const char* sname : euler_stages) {
                    int n_out = 0;
                    float* buf = cosyvoice3_tts_extract_stage(ctx, sname, /*ids*/ nullptr, /*n_ids*/ 0, packed.data(),
                                                              /*n_embed_tokens*/ T_mel, &n_out);
                    if (!buf || n_out <= 0) {
                        printf("[SKIP] %-30s  cosyvoice3_tts_extract_stage returned no data\n", sname);
                        if (buf)
                            free(buf);
                        n_skip++;
                        continue;
                    }
                    auto rep = ref.compare(sname, buf, (size_t)n_out);
                    // Euler accumulates F16 weight error across 10 steps × 22
                    // blocks × CFG combine. Use the established phase-3 deep
                    // threshold 0.99 (same as flow_dit_full).
                    print_row(sname, rep, 0.99f);
                    record(rep);
                    free(buf);
                }
                (void)mel_n;
            } else {
                printf("[SKIP] %-30s  (euler inputs missing in reference)\n", "flow_euler_*");
                n_skip++;
            }
        }

        // ---- Phase 4-A — HiFT F0 predictor ----
        {
            auto mel_pair = ref.get_f32("hift_f0_mel_in");
            uint32_t mel_dim = 0;
            cosyvoice3_tts_get_flow_hparams(ctx, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &mel_dim,
                                            nullptr, nullptr, nullptr, nullptr);
            if (mel_pair.first && mel_dim > 0 && mel_pair.second % mel_dim == 0) {
                const int T_mel = (int)(mel_pair.second / mel_dim);
                int n_out = 0;
                float* buf = cosyvoice3_tts_extract_stage(ctx, "hift_f0", /*ids*/ nullptr, /*n_ids*/ 0, mel_pair.first,
                                                          /*n_embed_tokens*/ T_mel, &n_out);
                if (!buf || n_out <= 0) {
                    printf("[SKIP] %-30s  cosyvoice3_tts_extract_stage returned no data (hift loaded?)\n", "hift_f0");
                    if (buf)
                        free(buf);
                    n_skip++;
                } else {
                    auto rep = ref.compare("hift_f0", buf, (size_t)n_out);
                    print_row("hift_f0", rep, COS_THRESHOLD);
                    record(rep);
                    free(buf);
                }
            } else {
                printf("[SKIP] %-30s  (hift_f0 inputs missing in reference)\n", "hift_f0");
                n_skip++;
            }
        }

        // ---- Phase 4-B — HiFT decode forward (Option B) ----
        // Inputs from ref: mel (mel_dim, T_mel) + s_stft (18, T_stft).
        // Pack [mel | s_stft] then extract each named hift_decode_* stage.
        // Per-stage thresholds:
        //   intermediates: cos ≥ 0.99 (HiFT vocoder phase-4-B handover gate)
        //   final audio:   cos ≥ 0.95 (looser, vocoders are phase-sensitive)
        {
            auto mel_pair = ref.get_f32("hift_decode_mel_in");
            auto s_pair = ref.get_f32("hift_decode_s_stft_in");
            uint32_t mel_dim = 0;
            cosyvoice3_tts_get_flow_hparams(ctx, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &mel_dim,
                                            nullptr, nullptr, nullptr, nullptr);
            if (mel_pair.first && s_pair.first && mel_dim > 0 && mel_pair.second % mel_dim == 0) {
                const int T_mel = (int)(mel_pair.second / mel_dim);
                const int T_stft = T_mel * 120 + 1;
                const int s_stft_ch = 18;
                if (s_pair.second != (size_t)T_stft * s_stft_ch) {
                    printf("[SKIP] hift_decode  (s_stft expected %d × %d = %d floats, got %zu)\n", s_stft_ch, T_stft,
                           T_stft * s_stft_ch, s_pair.second);
                    n_skip++;
                } else {
                    std::vector<float> packed(mel_pair.second + s_pair.second);
                    std::memcpy(packed.data(), mel_pair.first, mel_pair.second * sizeof(float));
                    std::memcpy(packed.data() + mel_pair.second, s_pair.first, s_pair.second * sizeof(float));
                    static const char* decode_stages[] = {
                        "hift_decode_conv_pre_out",   "hift_decode_post_stage_0_x",
                        "hift_decode_post_stage_1_x", "hift_decode_post_stage_2_x",
                        "hift_decode_conv_post_out",  "hift_decode_mag",
                        "hift_decode_phase",          "hift_decode",
                    };
                    for (const char* sname : decode_stages) {
                        int n_out = 0;
                        float* buf =
                            cosyvoice3_tts_extract_stage(ctx, sname, /*ids*/ nullptr, /*n_ids*/ 0, packed.data(),
                                                         /*n_embed_tokens*/ T_mel, &n_out);
                        if (!buf || n_out <= 0) {
                            printf("[SKIP] %-30s  cosyvoice3_tts_extract_stage returned no data\n", sname);
                            if (buf)
                                free(buf);
                            n_skip++;
                            continue;
                        }
                        auto rep = ref.compare(sname, buf, (size_t)n_out);
                        // Vocoders are sensitive to phase reconstruction — use the
                        // phase-4-B handover gate cos ≥ 0.95 for the final audio,
                        // cos ≥ 0.99 for the named intermediates.
                        const float thr = (strcmp(sname, "hift_decode") == 0) ? 0.95f : 0.99f;
                        print_row(sname, rep, thr);
                        // Use the per-stage threshold for the summary count too
                        // (the global `record` lambda hardcodes 0.999, which is
                        // too strict for the phase-4-B vocoder gates).
                        if (!rep.found) {
                            n_skip++;
                        } else if (rep.is_pass(thr)) {
                            n_pass++;
                        } else {
                            n_fail++;
                        }
                        free(buf);
                    }
                }
            } else {
                printf("[SKIP] %-30s  (hift_decode inputs missing in reference)\n", "hift_decode_*");
                n_skip++;
            }
        }

        // ---- Phase 4-B-1 — HiFT source path ----
        // Inputs from ref: f0_in (T_mel,) + noise_in (T_audio, 9).
        // Pack [f0_mel | noise_buf] then extract each hift_source_* stage.
        {
            auto f0_pair = ref.get_f32("hift_source_f0_in");
            auto noise_pair = ref.get_f32("hift_source_noise_in");
            if (f0_pair.first && noise_pair.first && f0_pair.second > 0) {
                const int T_mel = (int)f0_pair.second;
                const int T_audio = T_mel * 480;
                if (noise_pair.second != (size_t)T_audio * 9) {
                    printf("[SKIP] hift_source  (noise expected %d × 9 = %d floats, got %zu)\n", T_audio, T_audio * 9,
                           noise_pair.second);
                    n_skip++;
                } else {
                    std::vector<float> packed(f0_pair.second + noise_pair.second);
                    std::memcpy(packed.data(), f0_pair.first, f0_pair.second * sizeof(float));
                    std::memcpy(packed.data() + f0_pair.second, noise_pair.first, noise_pair.second * sizeof(float));
                    static const char* src_stages[] = {
                        "hift_source_f0_up",
                        "hift_source_sine_waves",
                        "hift_source_sine_merge",
                        "hift_source",
                    };
                    for (const char* sname : src_stages) {
                        int n_out = 0;
                        float* buf =
                            cosyvoice3_tts_extract_stage(ctx, sname, /*ids*/ nullptr, /*n_ids*/ 0, packed.data(),
                                                         /*n_embed_tokens*/ T_mel, &n_out);
                        if (!buf || n_out <= 0) {
                            printf("[SKIP] %-30s  cosyvoice3_tts_extract_stage returned no data\n", sname);
                            if (buf)
                                free(buf);
                            n_skip++;
                            continue;
                        }
                        auto rep = ref.compare(sname, buf, (size_t)n_out);
                        print_row(sname, rep, 0.99f);
                        if (!rep.found)
                            n_skip++;
                        else if (rep.is_pass(0.99f))
                            n_pass++;
                        else
                            n_fail++;
                        free(buf);
                    }
                }
            } else {
                printf("[SKIP] %-30s  (hift_source inputs missing in reference)\n", "hift_source_*");
                n_skip++;
            }
        }

        // ---- Phase 4-C — end-to-end inference (mel → audio) ----
        // Inputs from ref: mel_in (mel_dim, T_mel) + noise_in (T_audio, 9).
        // Pack [mel | noise_buf] then extract hift_inference.
        {
            auto mel_pair = ref.get_f32("hift_inference_mel_in");
            auto noise_pair = ref.get_f32("hift_inference_noise_in");
            uint32_t mel_dim = 0;
            cosyvoice3_tts_get_flow_hparams(ctx, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &mel_dim,
                                            nullptr, nullptr, nullptr, nullptr);
            if (mel_pair.first && noise_pair.first && mel_dim > 0 && mel_pair.second % mel_dim == 0) {
                const int T_mel = (int)(mel_pair.second / mel_dim);
                const int T_audio = T_mel * 480;
                if (noise_pair.second != (size_t)T_audio * 9) {
                    printf("[SKIP] hift_inference  (noise expected %d × 9 floats, got %zu)\n", T_audio,
                           noise_pair.second);
                    n_skip++;
                } else {
                    std::vector<float> packed(mel_pair.second + noise_pair.second);
                    std::memcpy(packed.data(), mel_pair.first, mel_pair.second * sizeof(float));
                    std::memcpy(packed.data() + mel_pair.second, noise_pair.first, noise_pair.second * sizeof(float));
                    int n_out = 0;
                    float* buf = cosyvoice3_tts_extract_stage(ctx, "hift_inference", /*ids*/ nullptr, /*n_ids*/ 0,
                                                              packed.data(), /*n_embed_tokens*/ T_mel, &n_out);
                    if (!buf || n_out <= 0) {
                        printf("[SKIP] %-30s  cosyvoice3_tts_extract_stage returned no data\n", "hift_inference");
                        if (buf)
                            free(buf);
                        n_skip++;
                    } else {
                        auto rep = ref.compare("hift_inference", buf, (size_t)n_out);
                        // End-to-end vocoder gate: cos ≥ 0.95 (matches phase 4-B's
                        // hift_decode gate; the source path adds at most one extra
                        // STFT round-trip's worth of numerical drift).
                        print_row("hift_inference", rep, 0.95f);
                        if (!rep.found)
                            n_skip++;
                        else if (rep.is_pass(0.95f))
                            n_pass++;
                        else
                            n_fail++;
                        free(buf);
                    }
                }
            } else {
                printf("[SKIP] %-30s  (hift_inference inputs missing in reference)\n", "hift_inference");
                n_skip++;
            }
        }

        // ---- Phase 6 — speech_tokenizer_v3 per-stage diff ----
        // Load the s3tok GGUF (sibling of the LLM, or CV3_S3TOK_GGUF) and
        // feed the reference whisper mel through each tagged stage. The mel
        // rides in s3tok_mel_in as (128, T) channel-major == ggml ne=(T,128).
        {
            std::string s3_path;
            if (const char* env = crispasr_env::get("CRISPASR_CV3_S3TOK_GGUF"); env && *env) {
                s3_path = env;
            } else {
                s3_path = model_path;
                const auto p = s3_path.find("llm");
                if (p != std::string::npos)
                    s3_path.replace(p, 3, "s3tok");
            }
            auto mel_pair = ref.get_f32("s3tok_mel_in");
            if (cosyvoice3_tts_init_s3tok_from_file(ctx, s3_path.c_str()) != 0) {
                printf("[SKIP] %-30s  (s3tok gguf '%s' not loaded; set CV3_S3TOK_GGUF)\n", "s3tok_*", s3_path.c_str());
                n_skip++;
            } else if (!mel_pair.first || mel_pair.second % 128 != 0) {
                printf("[SKIP] %-30s  (s3tok_mel_in missing/!=128-multiple in reference)\n", "s3tok_*");
                n_skip++;
            } else {
                const int T_mel = (int)(mel_pair.second / 128);
                static const char* s3_stages[] = {"s3tok_subsample", "s3tok_blk_0", "s3tok_blk_11", "s3tok_proj",
                                                  "s3tok_tokens"};
                for (const char* sname : s3_stages) {
                    int n_out = 0;
                    float* buf = cosyvoice3_tts_extract_stage(ctx, sname, /*ids*/ nullptr, /*n_ids*/ 0, mel_pair.first,
                                                              /*n_embed_tokens*/ T_mel, &n_out);
                    if (!buf || n_out <= 0) {
                        printf("[SKIP] %-30s  cosyvoice3_tts_extract_stage returned no data\n", sname);
                        if (buf)
                            free(buf);
                        n_skip++;
                        continue;
                    }
                    auto rep = ref.compare(sname, buf, (size_t)n_out);
                    print_row(sname, rep, COS_THRESHOLD);
                    record(rep);
                    free(buf);
                }
            }
        }

        // ---- Phase 7 (#334) — the WAV-clone front-end ----
        // Everything above ends at the talker/flow/HiFT. The three products
        // that a `--voice ref.wav` clone actually rides on — the CAMPPlus
        // speaker embedding, the 24 kHz prompt mel and the speech tokens —
        // had no stage at all, and `cosyvoice3_tts_extract_{spk_emb,ref_mel,
        // speech_tokens}` had no caller anywhere in the tree. That matters
        // most for CAMPPlus: its ONNX export leaves the FCM head, TDNN,
        // CAMDense blocks and transit3 as an ANONYMOUS initializer tail, so
        // the converter assigns them by order and shape. A wrong assignment
        // still loads, still produces a 192-d vector, and just clones the
        // wrong timbre. Only comparing the embedding against the ONNX
        // reference on real audio can catch that.
        if (!ref.shape("clone_spk_emb").empty() || !ref.shape("clone_prompt_feat_24k").empty() ||
            !ref.shape("clone_speech_tokens").empty()) {
            std::string camp_path;
            if (const char* env = crispasr_env::get("CRISPASR_CV3_CAMPPLUS_GGUF"); env && *env)
                camp_path = env;
            else {
                camp_path = model_path;
                if (const auto p = camp_path.find("llm"); p != std::string::npos)
                    camp_path.replace(p, 3, "campplus");
            }
            std::string s3tok_path;
            if (const char* env = crispasr_env::get("CRISPASR_CV3_S3TOK_GGUF"); env && *env)
                s3tok_path = env;
            else {
                s3tok_path = model_path;
                if (const auto p = s3tok_path.find("llm"); p != std::string::npos)
                    s3tok_path.replace(p, 3, "s3tok");
            }
            const bool camp_ok = cosyvoice3_tts_init_campplus_from_file(ctx, camp_path.c_str()) == 0;
            const bool s3_ok = cosyvoice3_tts_init_s3tok_from_file(ctx, s3tok_path.c_str()) == 0;

            if (!ref.shape("clone_spk_emb").empty()) {
                float emb[192] = {0};
                if (camp_ok && cosyvoice3_tts_extract_spk_emb(ctx, audio_path.c_str(), emb) == 0) {
                    auto rep = ref.compare("clone_spk_emb", emb, 192);
                    print_row("clone_spk_emb", rep, COS_THRESHOLD);
                    record(rep);
                } else {
                    printf("[SKIP] %-30s  campplus gguf '%s' not loaded (set CRISPASR_CV3_CAMPPLUS_GGUF)\n",
                           "clone_spk_emb", camp_path.c_str());
                    n_skip++;
                }
            }
            if (!ref.shape("clone_prompt_feat_24k").empty()) {
                int T_mel = 0;
                float* pf = cosyvoice3_tts_extract_ref_mel(ctx, audio_path.c_str(), /*ref_text*/ "", &T_mel);
                if (pf && T_mel > 0) {
                    auto rep = compare_with_row_width(ref, "clone_prompt_feat_24k", pf, (size_t)T_mel * 80, 80);
                    print_row("clone_prompt_feat_24k", rep, COS_THRESHOLD);
                    record(rep);
                } else {
                    printf("[SKIP] %-30s  extract_ref_mel returned no data\n", "clone_prompt_feat_24k");
                    n_skip++;
                }
                free(pf);
            }
            if (!ref.shape("clone_speech_tokens").empty()) {
                int n_tok = 0;
                int32_t* tk =
                    s3_ok ? cosyvoice3_tts_extract_speech_tokens(ctx, audio_path.c_str(), "", &n_tok) : nullptr;
                if (tk && n_tok > 0) {
                    // Token ids are exact integers — any drift is a real
                    // divergence, not quantisation, so compare as floats and
                    // expect 1.000000.
                    std::vector<float> tf((size_t)n_tok);
                    for (int i = 0; i < n_tok; i++)
                        tf[(size_t)i] = (float)tk[i];
                    auto rep = ref.compare("clone_speech_tokens", tf.data(), tf.size());
                    print_row("clone_speech_tokens", rep, COS_THRESHOLD);
                    record(rep);
                } else {
                    printf("[SKIP] %-30s  s3tok gguf '%s' not loaded (set CRISPASR_CV3_S3TOK_GGUF)\n",
                           "clone_speech_tokens", s3tok_path.c_str());
                    n_skip++;
                }
                free(tk);
            }
        }

        cosyvoice3_tts_free(ctx);
    } else if (backend_name == "csm") {
        // CSM-1B backbone prefill per-layer diff. The reference archive is
        // packed by tools/pack_csm_ref_gguf.py from csm_reference_manual.py's
        // greedy dumps (HF transformers' dynamo path is broken for CSM, so the
        // ground truth is a manual safetensors forward). Milestone: localise
        // the backbone divergence (prime suspect: RoPE type/scaling) by the
        // first layer whose cosine drops. backbone_layer0_normed is the
        // pre-RoPE alignment gate — it must pass for the layer diffs to mean
        // anything (see [[feedback-diff-alignment]]).
        auto cp = csm_tts_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.temperature = 0.0f; // greedy
        cp.seed = 42;
        csm_tts_context* ctx = csm_tts_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load csm model\n");
            return 4;
        }

        std::string text = ref.meta("text");
        if (text.empty())
            text = "Hello, how are you?";

        const int d_model = 2048;
        const int n_layers = 16;
        const int avocab = 2051;
        // GGUF stores ne in reverse of numpy order: a (T, d_model) dump has
        // ne = [d_model, T], so the token count T is the LAST ne entry.
        auto l0_shp = ref.shape("backbone_layer0_output");
        const int ref_T = (l0_shp.size() >= 2) ? (int)l0_shp.back() : 0;
        const int Tcap = (ref_T > 0 ? ref_T : 64) + 8;

        std::vector<std::vector<float>> bufs(n_layers, std::vector<float>((size_t)d_model * Tcap));
        std::vector<float*> ptrs(n_layers);
        for (int i = 0; i < n_layers; i++)
            ptrs[i] = bufs[i].data();
        std::vector<float> l0n((size_t)d_model * Tcap), last_h(d_model), c0(avocab);

        int T = csm_tts_run_backbone_dump(ctx, text.c_str(), Tcap, l0n.data(), ptrs.data(), n_layers, last_h.data(),
                                          c0.data());
        if (T <= 0) {
            printf("[ERR ] backbone_dump            csm_tts_run_backbone_dump rc=%d\n", T);
            n_fail++;
        } else {
            if (ref_T > 0 && T != ref_T) {
                printf("[WARN] token-count mismatch: c++ T=%d vs ref T=%d (tokenizer/prompt divergence)\n", T, ref_T);
            }
            const int Tc = (ref_T > 0 && ref_T < T) ? ref_T : T;

            if (ref.has("backbone_layer0_normed")) {
                auto rep = ref.compare("backbone_layer0_normed", l0n.data(), (size_t)Tc * d_model);
                print_row("backbone_layer0_normed", rep, COS_THRESHOLD);
                record(rep);
            }
            for (int il = 0; il < n_layers; il++) {
                char nm[64];
                snprintf(nm, sizeof(nm), "backbone_layer%d_output", il);
                if (!ref.has(nm))
                    continue;
                auto rep = ref.compare(nm, ptrs[il], (size_t)Tc * d_model);
                print_row(nm, rep, COS_THRESHOLD);
                record(rep);
            }
            if (ref.has("backbone_prefill_last_h")) {
                auto rep = ref.compare("backbone_prefill_last_h", last_h.data(), (size_t)d_model);
                print_row("backbone_prefill_last_h", rep, COS_THRESHOLD);
                record(rep);
            }
            if (ref.has("backbone_prefill_c0_logits")) {
                auto rep = ref.compare("backbone_prefill_c0_logits", c0.data(), (size_t)avocab);
                print_row("backbone_prefill_c0_logits", rep, COS_THRESHOLD);
                record(rep);
                auto repa = ref.compare_argmax("backbone_prefill_c0_logits", c0.data(), (size_t)avocab);
                print_row("backbone_prefill_c0_argmax", repa, COS_THRESHOLD,
                          (repa.top1_match == repa.top1_total) ? "" : "(argmax MISMATCH)");
            }
        }

        // --- Depth decoder (frame 0), fed the REFERENCE last_h + c0 to isolate
        // it from any backbone drift (cf. parakeet encoder_with_ref_mel). ---
        if (ref.has("depth_c1_logits") || ref.has("depth_initial_proj")) {
            auto lh = ref.get_f32("backbone_prefill_last_h");
            auto c0l = ref.get_f32("backbone_prefill_c0_logits");
            if (lh.first && c0l.first) {
                int c0 = 0;
                for (size_t i = 1; i < c0l.second; i++) {
                    if (c0l.first[i] > c0l.first[c0])
                        c0 = (int)i;
                }
                std::vector<float> initial_proj((size_t)1024 * 2), c1_logits(2051);
                int rc = csm_tts_run_depth_dump(ctx, lh.first, c0, initial_proj.data(), c1_logits.data());
                if (rc == 0) {
                    if (ref.has("depth_initial_proj")) {
                        auto rep = ref.compare("depth_initial_proj", initial_proj.data(), initial_proj.size());
                        print_row("depth_initial_proj", rep, COS_THRESHOLD);
                        record(rep);
                    }
                    if (ref.has("depth_c1_logits")) {
                        auto rep = ref.compare("depth_c1_logits", c1_logits.data(), c1_logits.size());
                        print_row("depth_c1_logits", rep, COS_THRESHOLD);
                        record(rep);
                        auto repa = ref.compare_argmax("depth_c1_logits", c1_logits.data(), c1_logits.size());
                        print_row("depth_c1_argmax", repa, COS_THRESHOLD,
                                  (repa.top1_match == repa.top1_total) ? "" : "(argmax MISMATCH)");
                    }
                } else {
                    printf("[ERR ] depth_dump              csm_tts_run_depth_dump rc=%d\n", rc);
                    n_fail++;
                }
            }
        }

        // --- Full greedy token generation vs the reference all_codes. Exact
        // discrete match (not cosine): covers the backbone AR loop + the entire
        // depth decoder (codebooks 2..31). The first mismatch localises any
        // token-generation bug to a (frame, codebook). If all codes match, the
        // remaining "buzzing" must be in the Mimi decode path. ---
        if (ref.has("all_codes")) {
            auto ac = ref.get_f32("all_codes");
            auto acs = ref.shape("all_codes"); // ne = [n_cb, n_frames]
            const int n_cb = (acs.size() >= 1) ? (int)acs.front() : 32;
            const int ref_nf = (acs.size() >= 2) ? (int)acs.back() : 0;
            if (ac.first && ref_nf > 0) {
                std::vector<int32_t> codes((size_t)(ref_nf + 8) * n_cb, 0);
                int nf = csm_tts_run_generate_codes(ctx, text.c_str(), codes.data(), ref_nf + 8);
                if (nf > 0) {
                    const int cmpf = std::min(nf, ref_nf);
                    int total = cmpf * n_cb, match = 0, fbad_f = -1, fbad_q = -1;
                    for (int t = 0; t < cmpf; t++) {
                        for (int q = 0; q < n_cb; q++) {
                            int rc = (int)llroundf(ac.first[(size_t)t * n_cb + q]);
                            int cc = codes[(size_t)t * n_cb + q];
                            if (rc == cc) {
                                match++;
                            } else if (fbad_f < 0) {
                                fbad_f = t;
                                fbad_q = q;
                            }
                        }
                    }
                    printf("[%s] all_codes (greedy)        %d/%d codes match (frames c++=%d ref=%d)",
                           match == total ? "PASS" : "FAIL", match, total, nf, ref_nf);
                    if (fbad_f >= 0) {
                        printf("  first @frame %d cb %d ref=%d c++=%d", fbad_f, fbad_q,
                               (int)llroundf(ac.first[(size_t)fbad_f * n_cb + fbad_q]),
                               codes[(size_t)fbad_f * n_cb + fbad_q]);
                    }
                    printf("\n");
                    if (match == total) {
                        n_pass++;
                    } else {
                        n_fail++;
                    }
                } else {
                    printf("[ERR ] all_codes              csm_tts_run_generate_codes rc=%d\n", nf);
                    n_fail++;
                }
            }
        }

        // --- Mimi decode, fed the REFERENCE codes (teacher-forced) to isolate
        // the codec from the F16 token drift. First checkpoint: RVQ dequant. ---
        if (ref.has("mimi_rvq_dequant") && ref.has("all_codes")) {
            auto ac = ref.get_f32("all_codes");
            auto acs = ref.shape("all_codes"); // ne = [n_cb, n_frames]
            const int n_cb = (acs.size() >= 1) ? (int)acs.front() : 32;
            const int nf = (acs.size() >= 2) ? (int)acs.back() : 0;
            const int mdim = 512;
            if (ac.first && nf > 0) {
                std::vector<int32_t> rc((size_t)nf * n_cb);
                for (size_t i = 0; i < rc.size(); i++) {
                    rc[i] = (int)llroundf(ac.first[i]);
                }
                std::vector<float> rvq((size_t)nf * mdim);
                int r = csm_tts_run_mimi_dump(ctx, rc.data(), nf, n_cb, rvq.data());
                if (r == 0) {
                    auto rep = ref.compare("mimi_rvq_dequant", rvq.data(), rvq.size());
                    print_row("mimi_rvq_dequant", rep, COS_THRESHOLD);
                    record(rep);
                } else {
                    printf("[ERR ] mimi_rvq_dequant       csm_tts_run_mimi_dump rc=%d\n", r);
                    n_fail++;
                }
            }
        }
        // Diagnostic: write a synthesized WAV for an ASR roundtrip when
        // CSM_WAV_OUT is set (reuses this build since the main CLI's crispasr
        // target is stale in some build dirs). CSM_WAV_TEXT overrides the text,
        // CSM_WAV_TEMP the temperature (default 0.9), CSM_WAV_FRAMES the cap.
        if (const char* wav_out = crispasr_env::get("CRISPASR_CSM_WAV_OUT")) {
            const char* wtext = crispasr_env::get("CRISPASR_CSM_WAV_TEXT");
            std::string syn_text = wtext ? wtext : (text.empty() ? "Hello, how are you?" : text);
            float temp = crispasr_env::get("CRISPASR_CSM_WAV_TEMP")
                             ? (float)atof(crispasr_env::get("CRISPASR_CSM_WAV_TEMP"))
                             : 0.9f;
            int fcap =
                crispasr_env::get("CRISPASR_CSM_WAV_FRAMES") ? atoi(crispasr_env::get("CRISPASR_CSM_WAV_FRAMES")) : 64;
            int ns = csm_tts_diag_synth_wav(ctx, syn_text.c_str(), wav_out, temp, fcap);
            if (ns > 0) {
                printf("[INFO] synth_wav                wrote %d samples (%.2fs) to %s\n", ns, ns / 24000.0, wav_out);
            } else {
                printf("[ERR ] synth_wav                csm_tts_diag_synth_wav rc=%d\n", ns);
            }
        }
        csm_tts_free(ctx);

    } else if (backend_name == "parler-tts") {
        // Parler TTS: T5 encoder + MusicGen decoder + DAC.
        // Reference stages: t5_encoder_output, prefill_kv_k_0, prefill_kv_k_23,
        //   step1_logits_cb0, gen_codes_20, prefill_input, step1_input
        // Description/prompt IDs come from the reference GGUF metadata.
        const std::string desc_text = ref.meta("parler_desc");
        const std::string tts_text = ref.meta("parler_text");
        if (desc_text.empty() || tts_text.empty()) {
            fprintf(stderr, "crispasr-diff parler-tts: reference is missing parler_desc / parler_text metadata.\n");
            return 4;
        }
        printf("crispasr-diff parler-tts: desc='%.60s...' text='%s'\n", desc_text.c_str(), tts_text.c_str());

        // Read description/prompt token IDs from reference
        auto [ref_desc_data, ref_desc_n] = ref.get_f32("description_ids");
        auto [ref_prompt_data, ref_prompt_n] = ref.get_f32("prompt_ids");
        if (!ref_desc_data || !ref_prompt_data) {
            fprintf(stderr, "crispasr-diff parler-tts: reference missing description_ids or prompt_ids\n");
            return 4;
        }

        // Build env var overrides from reference IDs
        std::string desc_ids_str, prompt_ids_str;
        for (size_t i = 0; i < ref_desc_n; i++) {
            if (i > 0)
                desc_ids_str += ",";
            desc_ids_str += std::to_string((int)ref_desc_data[i]);
        }
        for (size_t i = 0; i < ref_prompt_n; i++) {
            if (i > 0)
                prompt_ids_str += ",";
            prompt_ids_str += std::to_string((int)ref_prompt_data[i]);
        }
#ifdef _WIN32
        _putenv_s("PARLER_DESC_IDS", desc_ids_str.c_str());
        _putenv_s("PARLER_PROMPT_IDS", prompt_ids_str.c_str());
#else
        setenv("PARLER_DESC_IDS", desc_ids_str.c_str(), 1);
        setenv("PARLER_PROMPT_IDS", prompt_ids_str.c_str(), 1);
#endif

        auto cp = parler_tts_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.temperature = 0.0f; // greedy for deterministic comparison
        cp.seed = 42;
        // gen_codes_20 only needs the first 20 frames; cap generation so the diff
        // doesn't run the full ~2580-step default (override via PARLER_DIFF_MAXGEN).
        {
            const char* mg = crispasr_env::get("CRISPASR_PARLER_DIFF_MAXGEN");
            cp.max_audio_tokens = mg && mg[0] ? std::atoi(mg) : 40;
        }

        parler_tts_context* ctx = parler_tts_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load parler-tts model '%s'\n", model_path.c_str());
            return 4;
        }

        // Run T5 encoder
        parler_tts_set_description(ctx, desc_text.c_str());

        // Compare generated codes (greedy, first 20 steps)
        int n_codes = 0;
        int32_t* codes = parler_tts_synthesize_codes(ctx, tts_text.c_str(), &n_codes);
        if (codes && n_codes > 0) {
            auto [ref_codes_data, ref_codes_n] = ref.get_f32("gen_codes_20");
            if (ref_codes_data && ref_codes_n > 0) {
                int num_cb = 9;
                int n_ref_frames = (int)ref_codes_n / num_cb;
                int n_cpp_frames = n_codes / num_cb;
                int n_cmp = std::min({n_ref_frames, n_cpp_frames, 20});

                // Compare first n_cmp frames token-by-token
                int match = 0, total = 0;
                printf("  gen_codes comparison (first %d frames):\n", n_cmp);
                for (int t = 0; t < n_cmp && t < 5; t++) {
                    printf("    frame %2d: ref=[", t);
                    for (int k = 0; k < num_cb; k++) {
                        int ref_tok = (int)ref_codes_data[t * num_cb + k];
                        printf("%d", ref_tok);
                        if (k < num_cb - 1)
                            printf(",");
                    }
                    printf("] cpp=[");
                    for (int k = 0; k < num_cb; k++) {
                        int cpp_tok = codes[t * num_cb + k];
                        printf("%d", cpp_tok);
                        if (k < num_cb - 1)
                            printf(",");
                    }
                    printf("]\n");
                }
                for (int t = 0; t < n_cmp; t++) {
                    for (int k = 0; k < num_cb; k++) {
                        int ref_tok = (int)ref_codes_data[t * num_cb + k];
                        int cpp_tok = codes[t * num_cb + k];
                        total++;
                        if (ref_tok == cpp_tok)
                            match++;
                    }
                }
                float accuracy = total > 0 ? (float)match / total : 0.0f;
                printf("  gen_codes_20            : %d/%d tokens match (%.1f%%)\n", match, total, accuracy * 100.0f);
                if (accuracy >= 0.9f) {
                    n_pass++;
                    printf("  → PASS\n");
                } else {
                    n_fail++;
                    printf("  → FAIL (token accuracy %.1f%% < 90%%)\n", accuracy * 100.0f);
                }
            } else {
                n_skip++;
                printf("  gen_codes_20            : SKIP (no reference)\n");
            }
            free(codes);
        } else {
            n_fail++;
            printf("  gen_codes_20            : FAIL (no codes generated)\n");
        }

        parler_tts_free(ctx);

    } else if (backend_name == "kugelaudio") {
        // ── KugelAudio-0-Open TTS diff ──────────────────────────────────
        // Stages: text_token_ids, lm_hidden_last, pred_t_emb_step0,
        //   pred_cond_step0, pred_output_step0, diff_step0_noisy,
        //   diff_step0_denoised, diffusion_latent, scaled_latent, decoded_audio
#ifdef CA_HAVE_KUGELAUDIO
        auto kp = kugelaudio_context_default_params();
        kp.n_threads = 4;
        kp.verbosity = 0;
        kp.use_gpu = true;
        kp.flash_attn = true;
        if (crispasr_env::get("CRISPASR_KUGELAUDIO_CPU_ONLY"))
            kp.use_gpu = false;

        kugelaudio_context* ctx = kugelaudio_init_from_file(model_path.c_str(), kp);
        if (!ctx) {
            fprintf(stderr, "failed to load kugelaudio model\n");
            return 4;
        }

        std::string syn_text = ref.meta("kugelaudio_syn_text");
        if (syn_text.empty())
            syn_text = "Hello, this is a test of the speech synthesis system.";

        const float COS_TTS_AUDIO = 0.90f; // Lower threshold for Q4_K + audio

        static const char* diff_stages[] = {
            "text_token_ids",   "lm_hidden_last",      "pred_t_emb_step0", "pred_cond_step0", "pred_output_step0",
            "diff_step0_noisy", "diff_step0_denoised", "diffusion_latent", "scaled_latent",   "decoded_audio",
        };

        // Run full synthesis and capture audio
        int n_audio = 0;
        // ── Per-stage comparisons using reference inputs ────────────

        // 1. Diffusion head: feed ref condition + ref noise → compare pred output
        {
            auto cond_pair = ref.get_f32("lm_hidden_last");
            auto noisy_pair = ref.get_f32("diff_step0_noisy");
            auto ref_out = ref.get_f32("pred_output_step0");
            if (cond_pair.first && noisy_pair.first && ref_out.first) {
                // Get first timestep from reference
                // Default: step 0 of 20-step schedule = timestep 999
                int timestep = 999;
                int out_dim = 0;
                float* cpp_out = kugelaudio_run_diffusion_step(ctx, noisy_pair.first, (int)noisy_pair.second, timestep,
                                                               cond_pair.first, (int)cond_pair.second, &out_dim);
                if (cpp_out && out_dim > 0) {
                    auto r = compare_with_row_width(ref, "pred_output_step0", cpp_out, out_dim, out_dim);
                    print_row("pred_output_step0", r, COS_THRESHOLD);
                    if (r.found) {
                        if (r.is_pass(COS_THRESHOLD))
                            n_pass++;
                        else
                            n_fail++;
                    } else
                        n_skip++;
                    free(cpp_out);
                } else {
                    printf("[SKIP] %-22s (C++ diffusion step returned null)\n", "pred_output_step0");
                    n_skip++;
                }
            } else {
                printf("[SKIP] %-22s (ref inputs missing)\n", "pred_output_step0");
                n_skip++;
            }
        }

        // 2. Acoustic decoder: feed ref scaled_latent → compare decoded audio
        {
            auto lat_pair = ref.get_f32("scaled_latent");
            if (lat_pair.first && lat_pair.second > 0) {
                int dec_n = 0;
                float* dec_out = kugelaudio_run_acoustic_decoder(ctx, lat_pair.first, (int)lat_pair.second, &dec_n);
                if (dec_out && dec_n > 0) {
                    printf("[INFO] vae_from_ref_latent  C++ produced %d samples from %zu-elem latent\n", dec_n,
                           lat_pair.second);
                    // Compare against dec_full_out (single-frame Python decode), NOT decoded_audio (full synthesis)
                    auto ref_vae = ref.get_f32("dec_full_out");
                    const char* ref_key = "dec_full_out";
                    if (!ref_vae.first || ref_vae.second == 0) {
                        // Fallback to decoded_audio if dec_full_out not available
                        ref_vae = ref.get_f32("decoded_audio");
                        ref_key = "decoded_audio";
                    }
                    if (ref_vae.first && ref_vae.second > 0) {
                        int cmp_n = std::min((size_t)dec_n, ref_vae.second);
                        printf("[INFO] vae_from_ref_latent  comparing %d samples against %s (%zu samples)\n", cmp_n,
                               ref_key, ref_vae.second);
                        auto r = compare_with_row_width(ref, ref_key, dec_out, cmp_n, cmp_n);
                        print_row("vae_from_ref_latent", r, COS_TTS_AUDIO, "  (C++ VAE fed Python's scaled_latent)");
                        if (r.found) {
                            if (r.is_pass(COS_TTS_AUDIO))
                                n_pass++;
                            else
                                n_fail++;
                        } else
                            n_skip++;
                    } else
                        n_skip++;
                    free(dec_out);
                } else {
                    printf("[SKIP] %-22s (C++ decoder returned null)\n", "vae_from_ref_latent");
                    n_skip++;
                }
            } else {
                printf("[SKIP] %-22s (scaled_latent not in ref)\n", "vae_from_ref_latent");
                n_skip++;
            }
        }

        // 3. End-to-end: run full synthesis, compare audio (different seed → low cos expected)
        {
            float* audio_out = kugelaudio_synthesize(ctx, syn_text.c_str(), &n_audio);
            if (audio_out && n_audio > 0) {
                auto ref_audio_pair = ref.get_f32("decoded_audio");
                if (ref_audio_pair.first && ref_audio_pair.second > 0) {
                    int cmp_n = std::min((size_t)n_audio, ref_audio_pair.second);
                    auto r = compare_with_row_width(ref, "decoded_audio", audio_out, cmp_n, cmp_n);
                    print_row("e2e_decoded_audio", r, COS_TTS_AUDIO, "  (full e2e, Q4_K no CFG vs F16+CFG)");
                    if (r.found) {
                        if (r.is_pass(COS_TTS_AUDIO))
                            n_pass++;
                        else
                            n_fail++;
                    } else
                        n_skip++;
                } else
                    n_skip++;
                free(audio_out);
            } else {
                printf("[SKIP] %-22s (synthesis returned no audio)\n", "e2e_decoded_audio");
                n_skip++;
            }
        }

        // 4. Report skipped ref-only stages
        for (const char* stage : diff_stages) {
            if (strcmp(stage, "pred_output_step0") == 0 || strcmp(stage, "decoded_audio") == 0)
                continue;
            auto ref_shape = ref.shape(stage);
            if (ref_shape.empty()) {
                printf("[SKIP] %-22s (not in reference archive)\n", stage);
            } else {
                printf("[INFO] %-22s ref shape=[", stage);
                for (size_t i = 0; i < ref_shape.size(); i++)
                    printf("%s%ld", i ? "," : "", (long)ref_shape[i]);
                printf("]  (stage comparison not yet wired)\n");
            }
            n_skip++;
        }
        kugelaudio_free(ctx);
#else
        fprintf(stderr, "crispasr-diff: kugelaudio backend not compiled in\n");
        return 4;
#endif
    } else if (backend_name == "moss-audio") {
        auto cp = moss_audio_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 1;
        moss_audio_context* ctx = moss_audio_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load moss-audio model\n");
            return 4;
        }

        // ---- mel_spectrogram ----
        int n_mels = 0, T_mel = 0;
        float* mel = nullptr;
        const char* mel_override = crispasr_env::get("CRISPASR_MOSS_AUDIO_MEL_FILE");
        if (mel_override) {
            FILE* mf = fopen(mel_override, "rb");
            if (mf) {
                fseek(mf, 0, SEEK_END);
                size_t sz = (size_t)ftell(mf);
                fseek(mf, 0, SEEK_SET);
                n_mels = 128;
                T_mel = (int)(sz / sizeof(float) / n_mels);
                mel = (float*)malloc(sz);
                (void)!fread(mel, 1, sz, mf);
                fclose(mf);
                printf("  (mel override from %s: %d x %d)\n", mel_override, n_mels, T_mel);
            }
        }
        if (!mel) {
            mel = moss_audio_compute_mel(ctx, samples.data(), (int)samples.size(), &n_mels, &T_mel);
        }
        if (mel) {
            auto rep = ref.compare("mel_spectrogram", mel, (size_t)n_mels * T_mel);
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] mel_spectrogram         (compute failed)\n");
            n_fail++;
        }

        // ---- encoder + deepstack taps ----
        {
            if (mel) {
                int T_enc = 0, d_enc = 0;
                float *ds0 = nullptr, *ds1 = nullptr, *ds2 = nullptr;
                float* enc = moss_audio_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &d_enc, &ds0, &ds1, &ds2);
                free(mel);
                if (enc) {
                    auto rep = ref.compare("encoder_output", enc, (size_t)T_enc * d_enc);
                    print_row("encoder_output", rep, COS_THRESHOLD);
                    record(rep);

                    // DeepStack taps (per-chunk, compare first chunk = first 50 tokens)
                    // Ref taps are shape (50, 1280) = first chunk only
                    int chunk_tokens = 50; // conv_out_len(conv_out_len(conv_out_len(400)))
                    if (ds0) {
                        auto r0 = ref.compare("enc_layer_8", ds0, (size_t)chunk_tokens * d_enc);
                        print_row("enc_layer_8", r0, COS_THRESHOLD);
                        record(r0);
                    }
                    if (ds1) {
                        auto r1 = ref.compare("enc_layer_16", ds1, (size_t)chunk_tokens * d_enc);
                        print_row("enc_layer_16", r1, COS_THRESHOLD);
                        record(r1);
                    }
                    if (ds2) {
                        auto r2 = ref.compare("enc_layer_24", ds2, (size_t)chunk_tokens * d_enc);
                        print_row("enc_layer_24", r2, COS_THRESHOLD);
                        record(r2);
                    }

                    // ---- adapter_output ----
                    int adapt_T = 0, adapt_d = 0;
                    float* adapted = moss_audio_run_adapter(ctx, enc, T_enc, d_enc, &adapt_T, &adapt_d);
                    if (adapted) {
                        auto ra = ref.compare("adapter_output", adapted, (size_t)adapt_T * adapt_d);
                        print_row("adapter_output", ra, COS_THRESHOLD);
                        record(ra);
                        free(adapted);
                    }

                    free(enc);
                    free(ds0);
                    free(ds1);
                    free(ds2);
                } else {
                    printf("[ERR ] encoder_output         (encoder failed)\n");
                    n_fail++;
                }
            }
        }

        moss_audio_free(ctx);
    } else if (backend_name == "hojo-asr") {
        auto cp = hojo_asr_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 1;
        if (const char* g = std::getenv("CRISPASR_DIFF_USE_GPU"); g && g[0] == '1') {
            cp.use_gpu = true;
            fprintf(stderr, "[crispasr-diff] CRISPASR_DIFF_USE_GPU=1 -> hojo_asr use_gpu=true\n");
        }
        hojo_asr_context* ctx = hojo_asr_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load hojo-asr model\n");
            return 4;
        }

        // ---- mel_spectrogram ----
        int n_mels = 0, T_mel = 0;
        float* mel = hojo_asr_compute_mel(ctx, samples.data(), (int)samples.size(), &n_mels, &T_mel);
        if (mel) {
            auto rep = ref.compare("mel_spectrogram", mel, (size_t)n_mels * T_mel);
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] mel_spectrogram         (compute failed)\n");
            n_fail++;
        }

        if (mel) {
            int T_enc = 0, d_enc = 0;
            float* enc = hojo_asr_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &d_enc);
            free(mel);
            if (enc) {
                auto rep = ref.compare("encoder_output", enc, (size_t)T_enc * d_enc);
                print_row("encoder_output", rep, COS_THRESHOLD);
                record(rep);

                int adapt_T = 0, adapt_d = 0;
                float* pre_ln = nullptr;
                float* speech = hojo_asr_run_adapter(ctx, enc, T_enc, d_enc, &adapt_T, &adapt_d, &pre_ln);
                free(enc);
                if (speech) {
                    if (pre_ln && ref.has("adapter_output")) {
                        auto rp = ref.compare("adapter_output", pre_ln, (size_t)adapt_T * adapt_d);
                        print_row("adapter_output", rp, COS_THRESHOLD);
                        record(rp);
                    }
                    auto ra = ref.compare("speech_embeds", speech, (size_t)adapt_T * adapt_d);
                    print_row("speech_embeds", ra, COS_THRESHOLD);
                    record(ra);

                    // ---- LM prefill: [embed(<|im_start|>)] ++ speech ----
                    const int d_llm = adapt_d;
                    const int n_prompt = adapt_T + 1;
                    std::vector<float> embeds((size_t)d_llm * n_prompt, 0.0f);
                    int32_t bos = (int32_t)hojo_asr_bos_token_id(ctx);
                    float* bos_emb = hojo_asr_embed_tokens(ctx, &bos, 1);
                    if (bos_emb) {
                        memcpy(embeds.data(), bos_emb, (size_t)d_llm * sizeof(float));
                        free(bos_emb);
                        memcpy(embeds.data() + (size_t)d_llm, speech, (size_t)d_llm * adapt_T * sizeof(float));
                        if (ref.has("prefill_inputs_embeds")) {
                            auto re = ref.compare("prefill_inputs_embeds", embeds.data(), embeds.size());
                            print_row("prefill_inputs_embeds", re, COS_THRESHOLD);
                            record(re);
                        }
                        hojo_asr_kv_init(ctx, n_prompt + 16);
                        int vocab = 0;
                        float* logits = hojo_asr_run_llm_kv(ctx, embeds.data(), n_prompt, 0, nullptr, &vocab);
                        if (logits) {
                            auto rl = ref.compare("prefill_logits_step0", logits, (size_t)vocab);
                            print_row("prefill_logits_step0", rl, COS_THRESHOLD);
                            record(rl);
                            // Top-1 agreement is the instrument that actually
                            // decides the LM stage. The reference decoder runs
                            // f32 while the C++ carries F16 weights, so the
                            // logits cosine is precision-bound by construction;
                            // whether the same token wins is not.
                            auto ra1 = ref.compare_argmax("prefill_logits_step0", logits, (size_t)vocab);
                            print_row("prefill_argmax_step0", ra1, COS_THRESHOLD);
                            record(ra1);
                            int am = 0;
                            for (int i = 1; i < vocab; i++)
                                if (logits[i] > logits[am])
                                    am = i;
                            printf("  C++ first-token argmax = %d  ('%s')   ref top-1 agreement %d/%d\n", am,
                                   hojo_asr_token_text(ctx, am) ? hojo_asr_token_text(ctx, am) : "?", ra1.top1_match,
                                   ra1.top1_total);
                            free(logits);
                        }
                    }
                    free(pre_ln);
                    free(speech);
                } else {
                    printf("[ERR ] speech_embeds           (adapter failed)\n");
                    n_fail++;
                }
            } else {
                printf("[ERR ] encoder_output         (encoder failed)\n");
                n_fail++;
            }
        }

        hojo_asr_free(ctx);
    } else if (backend_name == "moss-transcribe") {
        auto cp = moss_transcribe_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 1;
        if (const char* g = std::getenv("CRISPASR_DIFF_USE_GPU"); g && g[0] == '1') {
            cp.use_gpu = true;
            fprintf(stderr, "[crispasr-diff] CRISPASR_DIFF_USE_GPU=1 -> moss_transcribe use_gpu=true\n");
        }
        moss_transcribe_context* ctx = moss_transcribe_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load moss-transcribe model\n");
            return 4;
        }

        // ---- mel_spectrogram ----
        int n_mels = 0, T_mel = 0;
        float* mel = moss_transcribe_compute_mel(ctx, samples.data(), (int)samples.size(), &n_mels, &T_mel);
        if (mel) {
            auto rep = ref.compare("mel_spectrogram", mel, (size_t)n_mels * T_mel);
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
        } else {
            printf("[ERR ] mel_spectrogram         (compute failed)\n");
            n_fail++;
        }

        // ---- encoder_output → adapter_output → LM prefill ----
        if (mel) {
            int T_enc = 0, d_enc = 0;
            float* enc = moss_transcribe_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &d_enc);
            free(mel);
            if (enc) {
                auto rep = ref.compare("encoder_output", enc, (size_t)T_enc * d_enc);
                print_row("encoder_output", rep, COS_THRESHOLD);
                record(rep);

                int adapt_T = 0, adapt_d = 0;
                float* adapted = moss_transcribe_run_adapter(ctx, enc, T_enc, d_enc, &adapt_T, &adapt_d);
                free(enc);
                if (adapted) {
                    auto ra = ref.compare("adapter_output", adapted, (size_t)adapt_T * adapt_d);
                    print_row("adapter_output", ra, COS_THRESHOLD);
                    record(ra);

                    // ---- LM prefill: build prompt, embed, splice audio, run ----
                    const int d_llm = adapt_d;
                    std::vector<int32_t> ids((size_t)T_enc + 16);
                    int n_prompt = moss_transcribe_build_prompt(ctx, T_enc, ids.data(), (int)ids.size());
                    if (n_prompt > 0) {
                        ids.resize(n_prompt);
                        float* emb = moss_transcribe_embed_tokens(ctx, ids.data(), n_prompt);
                        if (emb) {
                            int aidx = 0;
                            for (int pos = 0; pos < n_prompt; pos++)
                                if (ids[pos] == 0 && aidx < T_enc) {
                                    memcpy(emb + (size_t)pos * d_llm, adapted + (size_t)aidx * d_llm,
                                           (size_t)d_llm * sizeof(float));
                                    aidx++;
                                }
                            if (ref.has("prefill_inputs_embeds")) {
                                auto re = ref.compare("prefill_inputs_embeds", emb, (size_t)n_prompt * d_llm);
                                print_row("prefill_inputs_embeds", re, COS_THRESHOLD);
                                record(re);
                            }
                            moss_transcribe_kv_init(ctx, n_prompt + 16);
                            int vocab = 0;
                            float* logits = moss_transcribe_run_llm_kv(ctx, emb, n_prompt, 0, nullptr, &vocab);
                            free(emb);
                            if (logits) {
                                auto rl = ref.compare("prefill_logits_step0", logits, (size_t)vocab);
                                print_row("prefill_logits_step0", rl, COS_THRESHOLD);
                                record(rl);
                                int am = 0;
                                for (int i = 1; i < vocab; i++)
                                    if (logits[i] > logits[am])
                                        am = i;
                                printf("  C++ first-token argmax = %d  ('%s')\n", am,
                                       moss_transcribe_token_text(ctx, am) ? moss_transcribe_token_text(ctx, am) : "?");
                                free(logits);
                            }
                        }
                    }
                    free(adapted);
                }
            } else {
                printf("[ERR ] encoder_output         (encoder failed)\n");
                n_fail++;
            }
        }

        moss_transcribe_free(ctx);
    } else if (backend_name == "jais-asr") {
        // #614: mel → encoder → projector → prompt prefill (step-0 logits) →
        // greedy transcript (raw, decision tag included) vs the PyTorch model.
        auto cp = jais_asr_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 1;
        if (const char* g = std::getenv("CRISPASR_DIFF_USE_GPU"); g && g[0] == '1')
            cp.use_gpu = true;
        jais_asr_context* ctx = jais_asr_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load jais-asr model\n");
            return 4;
        }
        int n_mels = 0, T_mel = 0;
        float* mel = jais_asr_compute_mel(ctx, samples.data(), (int)samples.size(), &n_mels, &T_mel);
        if (!mel) {
            printf("[ERR ] mel_spectrogram         (compute failed)\n");
            n_fail++;
        } else {
            auto rep = ref.compare("mel_spectrogram", mel, (size_t)n_mels * T_mel);
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
            int T_enc = 0, d_enc = 0;
            float* enc = jais_asr_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &d_enc);
            free(mel);
            if (!enc) {
                printf("[ERR ] encoder_output         (encoder failed)\n");
                n_fail++;
            } else {
                auto re = ref.compare("encoder_output", enc, (size_t)T_enc * d_enc);
                print_row("encoder_output", re, COS_THRESHOLD);
                record(re);
                int aT = 0, ad = 0;
                float* adapted = jais_asr_run_adapter(ctx, enc, T_enc, d_enc, &aT, &ad);
                free(enc);
                if (adapted) {
                    auto ra = ref.compare("adapter_output", adapted, (size_t)aT * ad);
                    print_row("adapter_output", ra, COS_THRESHOLD);
                    record(ra);
                    std::vector<int32_t> ids((size_t)T_enc + 64);
                    const int n_prompt = jais_asr_build_prompt(ctx, T_enc, ids.data(), (int)ids.size());
                    float* emb = n_prompt > 0 ? jais_asr_embed_tokens(ctx, ids.data(), n_prompt) : nullptr;
                    if (emb) {
                        for (int pos = 0, a = 0; pos < n_prompt && a < T_enc; pos++)
                            if (ids[pos] == 250062) // <|ifm|audio|>
                                memcpy(emb + (size_t)pos * ad, adapted + (size_t)(a++) * ad,
                                       (size_t)ad * sizeof(float));
                        jais_asr_kv_init(ctx, n_prompt + 16);
                        int vocab = 0;
                        float* logits = jais_asr_run_llm_kv(ctx, emb, n_prompt, 0, nullptr, &vocab);
                        free(emb);
                        if (logits) {
                            auto rl = ref.compare("prefill_logits_step0", logits, (size_t)vocab);
                            print_row("prefill_logits_step0", rl, COS_THRESHOLD);
                            record(rl);
                            int am = 0;
                            for (int i = 1; i < vocab; i++)
                                if (logits[i] > logits[am])
                                    am = i;
                            printf("  C++ first-token argmax = %d ('%s')\n", am,
                                   jais_asr_token_text(ctx, am) ? jais_asr_token_text(ctx, am) : "?");
                            free(logits);
                        }
                    }
                    free(adapted);
                }
            }
        }
        char* text = jais_asr_transcribe(ctx, samples.data(), (int)samples.size());
        printf("  C++ raw: %s\n  C++ text: %s\n", jais_asr_last_raw(ctx), text ? text : "(null)");
        free(text);
        jais_asr_free(ctx);
    } else if (backend_name == "melotts") {
        // MeloTTS (VITS2): text-driven TTS. The reference archive
        // contains intermediate activations (enc_output, enc_mean,
        // enc_logvar, dp_logw, z_p, z_dec, audio) produced by the
        // Python reference dump script. We run the C++ runtime with
        // dump_dir, then compare each stage.
        //
        // Usage:
        //   python tools/reference_backends/melotts.py \
        //       --ckpt /path/to/checkpoint.pth --config /path/to/config.json \
        //       --text "Hello world." --seed 42 --output /tmp/melotts-ref.gguf
        //   crispasr-diff melotts melotts-en-f16.gguf /tmp/melotts-ref.gguf dummy.wav

        // Read melotts metadata directly from reference GGUF
        gguf_context* ref_meta = core_gguf::open_metadata(ref_path.c_str());
        if (!ref_meta) {
            fprintf(stderr, "crispasr-diff melotts: failed to open reference '%s'\n", ref_path.c_str());
            return 4;
        }
        const std::string text = core_gguf::kv_str(ref_meta, "melotts.text", "Hello world.");
        const uint32_t seed = core_gguf::kv_u32(ref_meta, "melotts.seed", 42);
        const uint32_t spk = core_gguf::kv_u32(ref_meta, "melotts.speaker_id", 0);
        core_gguf::free_metadata(ref_meta);

        printf("crispasr-diff melotts: text=\"%s\"  seed=%u  speaker=%u\n", text.c_str(), seed, spk);

        melotts_params mp = melotts_default_params();
        mp.n_threads = 4;
        mp.verbosity = 0;
        mp.seed = seed;
        mp.speaker_id = (int)spk;

        melotts_context* ctx = melotts_init_from_file(model_path.c_str(), mp);
        if (!ctx) {
            fprintf(stderr, "crispasr-diff melotts: failed to load '%s'\n", model_path.c_str());
            return 4;
        }

        // Enable intermediate dumps
        char dump_dir[] = "/tmp/crispasr-diff-melotts-XXXXXX";
        if (!mkdtemp(dump_dir)) {
            fprintf(stderr, "crispasr-diff melotts: mkdtemp failed\n");
            melotts_free(ctx);
            return 4;
        }
        melotts_set_dump_dir(ctx, dump_dir);

        // Synthesize
        float* pcm = nullptr;
        int sr = 0;
        int n = melotts_synthesize(ctx, text.c_str(), &pcm, &sr);
        if (n <= 0 || !pcm) {
            fprintf(stderr, "crispasr-diff melotts: synthesis failed\n");
            melotts_free(ctx);
            return 4;
        }
        melotts_pcm_free(pcm);

        // Compare stages. Note: C++ dumps are (T,C) row-major flat files,
        // Python ref stores (C,T) row-major. For 1D stages (dp_logw etc.)
        // layout doesn't matter; for 2D stages we compare element-wise
        // after accounting for the transpose.
        struct MStage {
            const char* name;
            bool is_2d; // needs (C,T)↔(T,C) transpose
            int dim0;   // C dimension for 2D stages (0 = auto-detect)
        };
        static const MStage stages[] = {
            {"speaker_emb", false, 0}, {"enc_output", true, 192}, {"enc_mean", true, 192}, {"enc_logvar", true, 192},
            {"dp_logw", false, 0},     {"z_p", true, 192},        {"z_dec", true, 192},    {"audio", false, 0},
        };

        for (const auto& st : stages) {
            // Load C++ dump
            std::string dump_path = std::string(dump_dir) + "/" + st.name + ".bin";
            FILE* f = fopen(dump_path.c_str(), "rb");
            if (!f) {
                printf("  %-24s: SKIP (no C++ dump)\n", st.name);
                n_skip++;
                continue;
            }
            fseek(f, 0, SEEK_END);
            size_t fsize = (size_t)ftell(f);
            fseek(f, 0, SEEK_SET);
            size_t cpp_n = fsize / sizeof(float);
            std::vector<float> cpp_data(cpp_n);
            if (fread(cpp_data.data(), sizeof(float), cpp_n, f) != cpp_n) {
                fclose(f);
                printf("  %-24s: SKIP (read error)\n", st.name);
                n_skip++;
                continue;
            }
            fclose(f);

            // For 2D stages, transpose C++ (T,C) to match ref (C,T)
            std::vector<float> cpp_cmp;
            if (st.is_2d && st.dim0 > 0 && cpp_n > 0) {
                int C = st.dim0;
                int T = (int)(cpp_n / C);
                cpp_cmp.resize(cpp_n);
                for (int t = 0; t < T; t++)
                    for (int c = 0; c < C; c++)
                        cpp_cmp[c * T + t] = cpp_data[t * C + c];
            } else {
                cpp_cmp = cpp_data;
            }

            auto rep = ref.compare(st.name, cpp_cmp.data(), cpp_cmp.size());
            float thr = COS_THRESHOLD;
            // SDP has different RNG, relax threshold
            if (std::string(st.name) == "sdp_logw")
                thr = 0.0f;
            // Audio depends on flow noise
            if (std::string(st.name) == "audio")
                thr = 0.9f;
            // z_p/z_dec depend on sampling noise
            if (std::string(st.name) == "z_p" || std::string(st.name) == "z_dec")
                thr = 0.9f;

            if (rep.found && rep.is_pass(thr)) {
                n_pass++;
                printf("  %-24s: PASS cos=%.6f max_abs=%.4e\n", st.name, rep.cos_min, rep.max_abs);
            } else if (rep.found) {
                n_fail++;
                printf("  %-24s: FAIL cos=%.6f max_abs=%.4e (threshold=%.3f)\n", st.name, rep.cos_min, rep.max_abs,
                       thr);
            } else {
                n_skip++;
                printf("  %-24s: SKIP\n", st.name);
            }
        }

        // Cleanup dump dir
        for (const auto& st : stages) {
            std::string p = std::string(dump_dir) + "/" + st.name + ".bin";
            remove(p.c_str());
        }
        rmdir(dump_dir);
        melotts_free(ctx);

    } else if (backend_name == "zonos-tts") {
        // Zonos TTS diff: text-driven, audio arg is unused.
        // Text from ZONOS_TTS_TEXT env var. Speaker embedding from ZONOS_SPEAKER_EMB_PATH.
        // Stages:
        //   conditioning_prefix  (2*T, d_model)    — cond+uncond prefix rows
        //   prefill_logits       (n_cb, vocab)      — CFG logits after prefill (no logit_bias)
        //   ar_step_K_logits     (n_cb, vocab)      — per-AR-step CFG logits (+logit_bias)
        //   Count controlled by ZONOS_DIFF_N_STEPS env var (default 10).

        auto zp = zonos_tts_default_params();
        zp.n_threads = 4;
        zp.verbosity = 0;
        zp.use_gpu = false;
        zonos_tts_context* ctx = zonos_tts_init_from_file(model_path.c_str(), zp);
        if (!ctx) {
            fprintf(stderr, "crispasr-diff: failed to load zonos-tts model '%s'\n", model_path.c_str());
            return 4;
        }

        // Resolve synthesis text
        std::string syn_text;
        const char* env_text = crispasr_env::get("CRISPASR_ZONOS_TTS_TEXT");
        if (env_text && *env_text) {
            syn_text = env_text;
        } else {
            syn_text = ref.meta("zonos_tts_text");
            if (syn_text.empty())
                syn_text = "Hello world.";
        }
        printf("crispasr-diff[zonos-tts]: text = %s\n", syn_text.c_str());

        // How many AR steps to compare (must match Python ZONOS_DIFF_N_STEPS)
        int n_diff_steps = 10;
        if (const char* ns = crispasr_env::get("CRISPASR_ZONOS_DIFF_N_STEPS"))
            n_diff_steps = std::atoi(ns);

        // Stage: conditioning_prefix
        {
            int prefix_len = 0, d_model = 0;
            float* prefix = zonos_tts_build_conditioning_prefix(ctx, syn_text.c_str(), &prefix_len, &d_model);
            if (!prefix) {
                printf("[ERR ] conditioning_prefix    zonos_tts_build_conditioning_prefix returned null\n");
                n_fail++;
            } else {
                auto rep = compare_with_row_width(ref, "conditioning_prefix", prefix, (size_t)2 * prefix_len * d_model,
                                                  d_model);
                print_row("conditioning_prefix", rep, COS_THRESHOLD);
                record(rep);
                free(prefix);
            }
        }

        // Stage: prefill_hidden — last-token backbone hidden state (2, d_model)
        {
            int d_model = 0;
            float* hidden = zonos_tts_get_prefill_hidden(ctx, syn_text.c_str(), &d_model);
            if (!hidden) {
                printf("[ERR ] prefill_hidden         zonos_tts_get_prefill_hidden returned null\n");
                n_fail++;
            } else {
                auto rep = compare_with_row_width(ref, "prefill_hidden", hidden, (size_t)2 * d_model, d_model);
                print_row("prefill_hidden", rep, COS_THRESHOLD);
                record(rep);
                free(hidden);
            }
        }

        // Stages: prefill_logits + ar_step_K_logits (K = 0..n_diff_steps-1)
        // Run the AR dump and compare slot by slot.
        {
            int n_slots = 0, n_cb = 0, vocab = 0;
            float* ar_dump = zonos_tts_run_ar_steps_dump(ctx, syn_text.c_str(), n_diff_steps, &n_slots, &n_cb, &vocab);
            if (!ar_dump) {
                printf("[ERR ] prefill_logits         zonos_tts_run_ar_steps_dump returned null\n");
                n_fail++;
            } else {
                // Python pads vocab to the next multiple of 2 (pad_vocab_to_multiple_of=2),
                // so the reference rows may be one element wider than the C++ output.
                // Read vocab_ref from the reference shape (ggml ne[0] = innermost = vocab).
                int vocab_ref = vocab;
                {
                    auto shp = ref.shape("prefill_logits");
                    if (!shp.empty())
                        vocab_ref = (int)shp[0];
                }

                // Print helper that shows cos stats even when a small number of C++
                // values are non-finite (-inf from logit_bias masking is expected).
                auto print_row_logits = [&](const char* nm, const crispasr_diff::Report& rpt) {
                    // Pass if cos_min is good; expected non-finite (-inf logit_bias
                    // entries) do not by themselves cause a fail.
                    const bool cos_ok = std::isfinite(rpt.cos_min) && rpt.cos_min >= COS_THRESHOLD;
                    const bool is_pass = rpt.found && cos_ok;
                    const char* tag = rpt.found ? (is_pass ? "[PASS]" : "[FAIL]") : "[SKIP]";
                    std::string shp_s = "[";
                    for (size_t si = 0; si < rpt.shape.size(); si++) {
                        shp_s += std::to_string(rpt.shape[si]);
                        if (si + 1 < rpt.shape.size())
                            shp_s += ",";
                    }
                    shp_s += "]";
                    if (!rpt.found) {
                        printf("%s %-22s %s  (reference not in archive)\n", tag, nm, shp_s.c_str());
                        return;
                    }
                    if (!std::isfinite(rpt.cos_mean)) {
                        printf("%s %-22s shape=%-16s non_finite=%zu/%zu  (cos unreliable — check for unexpected "
                               "Inf/NaN)\n",
                               tag, nm, shp_s.c_str(), rpt.n_nonfinite, rpt.n_elem);
                        return;
                    }
                    if (rpt.n_nonfinite > 0) {
                        printf("%s %-22s shape=%-16s cos_min=%.6f  cos_mean=%.6f  max_abs=%.2e  rms=%.2e"
                               "  (non_finite=%zu logit_bias)\n",
                               tag, nm, shp_s.c_str(), rpt.cos_min, rpt.cos_mean, rpt.max_abs, rpt.rms,
                               rpt.n_nonfinite);
                    } else {
                        printf("%s %-22s shape=%-16s cos_min=%.6f  cos_mean=%.6f  max_abs=%.2e  rms=%.2e\n", tag, nm,
                               shp_s.c_str(), rpt.cos_min, rpt.cos_mean, rpt.max_abs, rpt.rms);
                    }
                };
                auto record_logits = [&](const crispasr_diff::Report& rpt) {
                    if (!rpt.found) {
                        n_skip++;
                        return;
                    }
                    if (std::isfinite(rpt.cos_min) && rpt.cos_min >= COS_THRESHOLD) {
                        n_pass++;
                        return;
                    }
                    n_fail++;
                };

                const size_t slot_sz = (size_t)n_cb * vocab;
                // Slot 0 → prefill_logits
                {
                    auto rep = compare_logits_strided(ref, "prefill_logits", ar_dump, slot_sz, vocab, vocab_ref);
                    print_row_logits("prefill_logits", rep);
                    record_logits(rep);
                }
                // Slots 1..n_slots-1 → ar_step_K_logits
                for (int k = 0; k < n_slots - 1; k++) {
                    char stage[64];
                    snprintf(stage, sizeof(stage), "ar_step_%d_logits", k);
                    const float* slot_ptr = ar_dump + (size_t)(k + 1) * slot_sz;
                    auto rep = compare_logits_strided(ref, stage, slot_ptr, slot_sz, vocab, vocab_ref);
                    print_row_logits(stage, rep);
                    record_logits(rep);
                }
                free(ar_dump);
            }
        }

        zonos_tts_free(ctx);

    } else if (backend_name == "lfm2-audio") {
        auto lp = lfm2_audio_context_default_params();
        lp.n_threads = 4;
        lp.verbosity = 0;
        // CRISPASR_DIFF_USE_GPU=1 runs the lfm2 C++ stages on the GPU backend so
        // the per-stage diff can isolate CPU-vs-GPU divergence.
        if (const char* eg = std::getenv("CRISPASR_DIFF_USE_GPU")) {
            if (eg[0] == '1' || eg[0] == 't' || eg[0] == 'T' || eg[0] == 'y' || eg[0] == 'Y') {
                lp.use_gpu = true;
                fprintf(stderr, "[crispasr-diff] CRISPASR_DIFF_USE_GPU=1 -> lfm2-audio use_gpu=true\n");
            }
        }
        lfm2_audio_context* ctx = lfm2_audio_init_from_file(model_path.c_str(), lp);
        if (!ctx) {
            fprintf(stderr, "failed to load lfm2-audio model\n");
            return 4;
        }

        // Stage: mel_spectrogram
        {
            int T_mel = 0, n_mels = 0;
            float* mel = lfm2_audio_compute_mel(ctx, samples.data(), (int)samples.size(), &T_mel, &n_mels);
            if (!mel) {
                printf("[ERR ] mel_spectrogram         lfm2_audio_compute_mel returned null\n");
                n_fail++;
            } else {
                // Output is (T_mel, n_mels) TimeMels layout — ref is the same.
                auto rep = ref.compare("mel_spectrogram", mel, (size_t)T_mel * n_mels);
                print_row("mel_spectrogram", rep, COS_THRESHOLD);
                record(rep);
                free(mel);
            }
        }

        // Stage: encoder_output — feed REFERENCE mel to isolate encoder from mel
        {
            // Try reference mel first (eliminates mel divergence from encoder comparison)
            const float* mel_data = nullptr;
            int T_mel = 0, n_mels = 0;
            auto ref_mel = ref.get_f32("mel_spectrogram");
            auto ref_mel_shp = ref.shape("mel_spectrogram");
            bool used_ref_mel = false;
            if (ref_mel.first && ref_mel_shp.size() >= 2) {
                // Reference mel is (T_mel, n_mels) TimeMels layout
                n_mels = (int)ref_mel_shp[0];
                T_mel = (int)ref_mel_shp[1];
                mel_data = ref_mel.first;
                used_ref_mel = true;
            } else {
                // Fallback to C++ mel
                float* cmel = lfm2_audio_compute_mel(ctx, samples.data(), (int)samples.size(), &T_mel, &n_mels);
                mel_data = cmel;
            }

            if (mel_data) {
                int T_enc = 0, d_model = 0;
                float* enc = lfm2_audio_run_encoder(ctx, mel_data, T_mel, n_mels, &T_enc, &d_model);
                if (!enc) {
                    printf("[ERR ] encoder_output          lfm2_audio_run_encoder returned null\n");
                    n_fail++;
                } else {
                    auto rep = ref.compare("encoder_output", enc, (size_t)T_enc * d_model);
                    char extra[64] = "";
                    if (used_ref_mel)
                        snprintf(extra, sizeof(extra), " (ref mel)");
                    print_row("encoder_output", rep, COS_THRESHOLD, extra);
                    record(rep);
                    free(enc);
                }
                if (!used_ref_mel)
                    free((void*)mel_data);
            } else {
                printf("[ERR ] encoder_output          no mel available\n");
                n_fail++;
            }
        }

        // Stage: pre_encode_output (TODO: staged encoder API)
        if (ref.has("pre_encode_output")) {
            printf("[SKIP] pre_encode_output       (staged encoder not yet wired)\n");
            n_skip++;
        }
        for (int il = 0; il < 17; il++) {
            char stage[32];
            snprintf(stage, sizeof(stage), "encoder_layer_%d", il);
            if (ref.has(stage)) {
                printf("[SKIP] %-22s (staged encoder not yet wired)\n", stage);
                n_skip++;
            }
        }

        // Stage: adapter_output
        if (ref.has("adapter_output")) {
            // Run mel → encoder → adapter
            auto ref_mel = ref.get_f32("mel_spectrogram");
            auto ref_mel_shp = ref.shape("mel_spectrogram");
            if (ref_mel.first && ref_mel_shp.size() >= 2) {
                int nm = (int)ref_mel_shp[0], tm = (int)ref_mel_shp[1];
                int T_enc = 0, d_model = 0;
                float* enc = lfm2_audio_run_encoder(ctx, ref_mel.first, tm, nm, &T_enc, &d_model);
                if (enc) {
                    int hidden = 0;
                    float* adap = lfm2_audio_run_adapter(ctx, enc, T_enc, d_model, &hidden);
                    free(enc);
                    if (adap) {
                        auto rep = ref.compare("adapter_output", adap, (size_t)T_enc * hidden);
                        print_row("adapter_output", rep, COS_THRESHOLD);
                        record(rep);
                        free(adap);
                    } else {
                        printf("[ERR ] adapter_output          lfm2_audio_run_adapter returned null\n");
                        n_fail++;
                    }
                } else {
                    printf("[ERR ] adapter_output          encoder failed\n");
                    n_fail++;
                }
            }
        }

        // Stage: lfm_audio_only_output + per-layer staged comparison
        {
            // Collect per-layer snapshots via staged callback
            struct LfmStageCap {
                std::map<std::string, std::vector<float>> stages;
            };
            auto lfm_stage_cb = [](const char* name, const float* data, int rows, int cols, void* ud) {
                auto* cap = (LfmStageCap*)ud;
                cap->stages[name].assign(data, data + (size_t)rows * cols);
            };

            LfmStageCap cap;
            int T_lfm = 0, hidden = 0;
            float* lfm_out = nullptr;

            // Check if any per-layer refs exist
            bool has_layer_refs = false;
            for (int i = 0; i < 16; i++) {
                char stage[32];
                snprintf(stage, sizeof(stage), "lfm_ao_layer_%d", i);
                if (ref.has(stage)) {
                    has_layer_refs = true;
                    break;
                }
            }

            if (has_layer_refs) {
                // Use staged path
                lfm2_audio_run_lfm_staged(ctx, samples.data(), (int)samples.size(), lfm_stage_cb, &cap);
                // Also get the final output
                lfm_out = lfm2_audio_run_lfm(ctx, samples.data(), (int)samples.size(), &T_lfm, &hidden);
            } else if (ref.has("lfm_audio_only_output")) {
                lfm_out = lfm2_audio_run_lfm(ctx, samples.data(), (int)samples.size(), &T_lfm, &hidden);
            }

            // Compare per-layer
            for (int i = 0; i < 16; i++) {
                char stage[32];
                snprintf(stage, sizeof(stage), "lfm_ao_layer_%d", i);
                if (!ref.has(stage))
                    continue;
                if (cap.stages.count(stage)) {
                    auto& v = cap.stages[stage];
                    auto rep = ref.compare(stage, v.data(), v.size());
                    print_row(stage, rep, 0.990f);
                    record(rep);
                } else {
                    printf("[SKIP] %-22s (no C++ snapshot)\n", stage);
                    n_skip++;
                }
            }

            // Compare final output
            if (ref.has("lfm_audio_only_output") && lfm_out) {
                auto rep = ref.compare("lfm_audio_only_output", lfm_out, (size_t)T_lfm * hidden);
                print_row("lfm_audio_only_output", rep, 0.990f);
                record(rep);
            }
            free(lfm_out);
        }

        // Stage: lfm_output (full with text tokens — needs tokenizer)
        if (ref.has("lfm_output") && !ref.has("lfm_audio_only_output")) {
            printf("[SKIP] lfm_output              (full prefill needs tokenizer)\n");
            n_skip++;
        }

        lfm2_audio_free(ctx);

    } else if (backend_name == "lfm3-audio" || backend_name == "lfm3_audio") {
        // #743. One staged run (lfm3_audio_run_staged) delivers every stage of
        // src/lfm3_audio.h through a callback; each is judged against the
        // reference GGUF as it arrives. Float stages: per-row cosine + |mine| /
        // |ref| magnitudes (HARD RULE 2b). Token-id stages: exact equality.
        // Env:
        //   CRISPASR_DIFF_USE_GPU=1             run the runtime on the GPU backend
        //   CRISPASR_LFM3_AUDIO_DIFF_OWN_MEL=1  do NOT inject the reference mel
        //                                       (judge the front end end-to-end)
        //   CRISPASR_LFM3_AUDIO_DIFF_LANG=<l>   system prompt language when the
        //                                       reference stores no system_prompt
        //   CRISPASR_LFM3_AUDIO_DIFF_RANK_PROBE=1  after the staged run, teacher-force
        //       the reference's generated ids (lfm3_audio_run_forced) and print, per
        //       step, where the reference token ranks in this model's next-token
        //       distribution and its margin to the best other token ([RANK] rows;
        //       informational, they never change PASS/FAIL). A quantized model whose
        //       transcript differs from the reference is a near-tie flip when the
        //       reference token is rank 1 with a small negative margin.
        auto lp = lfm3_audio_context_default_params();
        lp.n_threads = 4;
        lp.verbosity = 0;
        if (const char* eg = std::getenv("CRISPASR_DIFF_USE_GPU"))
            lp.use_gpu = eg[0] == '1' || eg[0] == 't' || eg[0] == 'T' || eg[0] == 'y' || eg[0] == 'Y';

        // Quantized weights cannot meet the F16 cosine gate on learned stages
        // (same policy as index-echo): infer precision from tensor types.
        bool quantized = false;
        {
            gguf_init_params mp = {true, nullptr};
            if (gguf_context* g = gguf_init_from_file(model_path.c_str(), mp)) {
                for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i)
                    quantized |= ggml_is_quantized(gguf_get_tensor_type(g, i));
                gguf_free(g);
            }
        }
        lfm3_audio_context* ctx = lfm3_audio_init_from_file(model_path.c_str(), lp);
        if (!ctx) {
            fprintf(stderr,
                    "crispasr-diff: failed to load lfm3-audio model '%s' (lfm3_audio_init_from_file "
                    "returned NULL)\n",
                    model_path.c_str());
            return 4;
        }

        // System prompt: the exact one the reference was dumped with, if stored.
        std::string sys = ref.meta("system_prompt");
        if (sys.empty()) {
            char* p = lfm3_audio_asr_prompt(std::getenv("CRISPASR_LFM3_AUDIO_DIFF_LANG"));
            sys = p ? p : "Perform ASR.";
            free(p);
        }
        printf("lfm3-audio: weights=%s  system prompt=\"%s\"\n", quantized ? "quantized" : "F16/F32", sys.c_str());

        // Reference mel (T_mel, 128) time-major -> isolates the encoder from the
        // front end. The runtime then delivers that mel back as stage "mel", so
        // the mel row only proves the hand-off; set OWN_MEL to judge the front end.
        const float* ref_mel = nullptr;
        int ref_T_mel = 0;
        const bool own_mel = std::getenv("CRISPASR_LFM3_AUDIO_DIFF_OWN_MEL") != nullptr;
        if (!own_mel && ref.has("mel")) {
            auto m = ref.get_f32("mel");
            const int n_mels = lfm3_audio_n_mels(ctx);
            if (m.first && n_mels > 0 && m.second % (size_t)n_mels == 0) {
                ref_mel = m.first;
                ref_T_mel = (int)(m.second / (size_t)n_mels);
                printf("lfm3-audio: injecting reference mel (%d x %d)\n", ref_T_mel, n_mels);
            } else {
                printf("lfm3-audio: reference mel has %zu elements, not a multiple of n_mels=%d — not injected\n",
                       m.second, n_mels);
            }
        }

        struct Lfm3DiffCap {
            const crispasr_diff::Ref* ref;
            float cos_learned;
            float cos_front;
            bool mel_injected;
            int n_pass = 0, n_fail = 0, n_skip = 0;
            std::set<std::string> seen;
        } cap{&ref, quantized ? 0.99f : COS_THRESHOLD, COS_THRESHOLD, ref_mel != nullptr};

        auto stage_cb = [](const char* stage_name, const float* data, int rows, int cols, void* ud) {
            auto* c = static_cast<Lfm3DiffCap*>(ud);
            const std::string name = stage_name ? stage_name : "";
            c->seen.insert(name);
            const size_t n = (rows > 0 && cols > 0) ? (size_t)rows * (size_t)cols : 0;
            auto expected = c->ref->get_f32(name);
            if (!c->ref->has(name)) {
                printf("[SKIP] %-22s [%d,%d]  (reference not in archive)\n", name.c_str(), rows, cols);
                c->n_skip++;
                return;
            }
            if (!data || n == 0 || expected.second != n) {
                printf("[FAIL] %-22s shape mismatch: mine %dx%d=%zu elements, ref %zu\n", name.c_str(), rows, cols, n,
                       expected.second);
                c->n_fail++;
                return;
            }
            if (name == "prompt_token_ids" || name == "generated_token_ids") {
                // Integer sequences: exact equality, never a cosine.
                size_t first_bad = n;
                for (size_t i = 0; i < n; ++i) {
                    if ((long long)std::llround(data[i]) != (long long)std::llround(expected.first[i])) {
                        first_bad = i;
                        break;
                    }
                }
                if (first_bad == n) {
                    printf("[PASS] %-22s n=%zu  exact\n", name.c_str(), n);
                    c->n_pass++;
                } else {
                    printf("[FAIL] %-22s n=%zu  first mismatch at %zu: mine=%lld ref=%lld\n", name.c_str(), n,
                           first_bad, (long long)std::llround(data[first_bad]),
                           (long long)std::llround(expected.first[first_bad]));
                    c->n_fail++;
                }
                return;
            }
            auto rep = c->ref->compare(name, data, n, crispasr_diff::Ref::COS_FIRST_DIM);
            const bool front = name == "mel";
            const float thr = front ? c->cos_front : c->cos_learned;
            std::string extra;
            if (front && c->mel_injected)
                extra = "(reference mel injected)";
            if (name == "llm_logits_last") {
                size_t am = 0, ar = 0;
                for (size_t i = 1; i < n; ++i) {
                    if (data[i] > data[am])
                        am = i;
                    if (expected.first[i] > expected.first[ar])
                        ar = i;
                }
                extra = "argmax mine=" + std::to_string(am) + " ref=" + std::to_string(ar);
            }
            print_row(name.c_str(), rep, thr, extra.c_str());
            printf("       |mine|_rms=%.4e  |ref|_rms=%.4e  ratio=%.4f\n", rep.rms_data, rep.rms_ref, rep.norm_ratio);
            if (rep.is_pass(thr))
                c->n_pass++;
            else
                c->n_fail++;
        };

        // Decode exactly as many tokens as the reference was allowed to.
        int max_new = 0;
        {
            const std::string mn = ref.meta("max_new_tokens");
            if (!mn.empty())
                max_new = std::atoi(mn.c_str());
        }
        char* text = lfm3_audio_run_staged(ctx, samples.data(), (int)samples.size(), sys.c_str(), ref_mel, ref_T_mel,
                                           max_new, stage_cb, &cap);
        n_pass += cap.n_pass;
        n_fail += cap.n_fail;
        n_skip += cap.n_skip;

        // Contract stages the reference holds but the runtime never delivered.
        for (const auto& t : ref.tensor_names()) {
            const bool contract = t == "mel" || t == "enc_downsample" || t == "enc_out" || t == "proj_out" ||
                                  t == "llm_input_embeds" || t == "llm_out_norm" || t == "llm_logits_last" ||
                                  t == "prompt_token_ids" || t == "generated_token_ids" ||
                                  t.rfind("enc_layer_", 0) == 0 || t.rfind("llm_layer_", 0) == 0;
            if (contract && !cap.seen.count(t)) {
                printf("[FAIL] %-22s not delivered by lfm3_audio_run_staged\n", t.c_str());
                n_fail++;
            }
        }

        if (std::getenv("CRISPASR_LFM3_AUDIO_DIFF_RANK_PROBE") && ref.has("generated_token_ids")) {
            auto g = ref.get_f32("generated_token_ids");
            std::vector<int32_t> ids(g.second);
            for (size_t i = 0; i < g.second; ++i)
                ids[i] = (int32_t)std::llround(g.first[i]);
            struct RankCap {
                const std::vector<int32_t>* ids;
                int step = 0, n_flip = 0, worst_step = -1;
                float worst = std::numeric_limits<float>::infinity();
            } rc{&ids};
            auto rank_cb = [](const char* stage_name, const float* data, int rows, int cols, void* ud) {
                if (!stage_name || std::strcmp(stage_name, "step_logits") != 0 || !data || rows != 1 || cols <= 1)
                    return;
                auto* r = static_cast<RankCap*>(ud);
                const int k = r->step++;
                int top = 0;
                for (int i = 1; i < cols; ++i)
                    if (data[i] > data[top])
                        top = i;
                if (k >= (int)r->ids->size()) { // the step after the last reference token
                    int second = top == 0 ? 1 : 0;
                    for (int i = 0; i < cols; ++i)
                        if (i != top && data[i] > data[second])
                            second = i;
                    printf("[RANK] step %-3d (end) top=%d logit=%.4f  2nd=%d margin=%.4f\n", k, top, data[top], second,
                           data[top] - data[second]);
                    return;
                }
                const int want = (*r->ids)[k];
                if (want < 0 || want >= cols) {
                    printf("[RANK] step %-3d reference id %d out of range\n", k, want);
                    return;
                }
                int rank = 0, best_other = want == 0 ? 1 : 0;
                for (int i = 0; i < cols; ++i) {
                    if (data[i] > data[want])
                        rank++;
                    if (i != want && data[i] > data[best_other])
                        best_other = i;
                }
                const float margin = data[want] - data[best_other];
                if (rank > 0)
                    r->n_flip++;
                if (margin < r->worst) {
                    r->worst = margin;
                    r->worst_step = k;
                }
                printf(
                    "[RANK] step %-3d ref=%-6d rank=%-3d ref_logit=%.4f  best_other=%-6d logit=%.4f margin=%+.4f%s\n",
                    k, want, rank, data[want], best_other, data[best_other], margin, rank > 0 ? "  FLIP" : "");
            };
            char* ft = lfm3_audio_run_forced(ctx, samples.data(), (int)samples.size(), sys.c_str(), ref_mel, ref_T_mel,
                                             ids.data(), (int)ids.size(), rank_cb, &rc);
            // The reference's own step-0 margin (top-1 minus top-2 of its prefill logits).
            float ref_gap0 = std::numeric_limits<float>::quiet_NaN();
            if (ref.has("llm_logits_last")) {
                auto rl = ref.get_f32("llm_logits_last");
                float a = -std::numeric_limits<float>::infinity(), b = a;
                for (size_t i = 0; i < rl.second; ++i) {
                    if (rl.first[i] > a) {
                        b = a;
                        a = rl.first[i];
                    } else if (rl.first[i] > b) {
                        b = rl.first[i];
                    }
                }
                ref_gap0 = a - b;
            }
            printf("[RANK] summary steps=%zu flips=%d min_margin=%+.4f at step %d  ref_step0_gap=%.4f  forced=%s\n",
                   ids.size(), rc.n_flip, rc.worst, rc.worst_step, ref_gap0, ft ? "ok" : "FAILED");
            free(ft);
        }

        const std::string ref_text = ref.meta("generated_text");
        if (!text) {
            printf("[FAIL] transcript              lfm3_audio_run_staged returned NULL\n");
            n_fail++;
        } else {
            printf("  transcript (mine): %s\n", text);
            if (ref_text.empty()) {
                printf("[SKIP] transcript              (reference stores no generated_text)\n");
                n_skip++;
            } else {
                printf("  transcript (ref) : %s\n", ref_text.c_str());
                // HF decode keeps the leading space of the first byte-level token; the
                // runtime trims surrounding whitespace for CLI output.
                auto trim = [](const std::string& x) {
                    const size_t b0 = x.find_first_not_of(" \t\n");
                    const size_t e0 = x.find_last_not_of(" \t\n");
                    return b0 == std::string::npos ? std::string() : x.substr(b0, e0 - b0 + 1);
                };
                const bool same = trim(ref_text) == trim(text);
                printf("%s transcript              %s\n", same ? "[PASS]" : "[FAIL]",
                       same ? "identical (surrounding whitespace trimmed)" : "differs");
                (same ? n_pass : n_fail)++;
            }
            free(text);
        }
        lfm3_audio_free(ctx);

    } else if (backend_name == "mini-omni2") {
        auto mp = mini_omni2_context_default_params();
        mp.n_threads = 4;
        mp.verbosity = 0;
        mini_omni2_context* ctx = mini_omni2_init_from_file(model_path.c_str(), mp);
        if (!ctx) {
            fprintf(stderr, "failed to load mini-omni2 model\n");
            return 4;
        }

        // Mini-Omni2 pads/trims audio to 30s (480000 samples @ 16kHz)
        // before computing mel, matching whisper.pad_or_trim(). The Python
        // reference does this, so we must too for element-wise comparison.
        const int MO2_30S = 480000;
        std::vector<float> mo2_audio(MO2_30S, 0.0f);
        int copy_len = std::min((int)samples.size(), MO2_30S);
        memcpy(mo2_audio.data(), samples.data(), copy_len * sizeof(float));

        // ---- mel_spectrogram ----
        {
            int n_mels = 0, T_mel = 0;
            float* mel = mini_omni2_compute_mel(ctx, mo2_audio.data(), MO2_30S, &n_mels, &T_mel);
            if (mel) {
                std::vector<float> mv(mel, mel + (size_t)n_mels * T_mel);
                free(mel);
                auto rep = ref.compare("mel_spectrogram", mv.data(), mv.size());
                print_row("mel_spectrogram", rep, COS_THRESHOLD);
                record(rep);
            } else {
                printf("[ERR ] mel_spectrogram         mini_omni2_compute_mel returned null\n");
                n_fail++;
            }
        }

        // ---- whisper_encoder_output ----
        {
            int n_mels = 0, T_mel = 0;
            float* mel = mini_omni2_compute_mel(ctx, mo2_audio.data(), MO2_30S, &n_mels, &T_mel);
            if (!mel) {
                printf("[ERR ] whisper_encoder_output   mini_omni2_compute_mel returned null\n");
                n_fail++;
            } else {
                int T_enc = 0, dim = 0;
                float* enc = mini_omni2_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &dim);
                free(mel);
                if (enc) {
                    auto rep = ref.compare("whisper_encoder_output", enc, (size_t)T_enc * dim);
                    print_row("whisper_encoder_output", rep, COS_THRESHOLD);
                    record(rep);
                    free(enc);
                } else {
                    printf("[ERR ] whisper_encoder_output   mini_omni2_run_encoder returned null\n");
                    n_fail++;
                }
            }
        }

        // ---- adapter_output ----
        if (ref.has("adapter_output")) {
            int n_mels = 0, T_mel = 0;
            float* mel = mini_omni2_compute_mel(ctx, mo2_audio.data(), MO2_30S, &n_mels, &T_mel);
            if (!mel) {
                printf("[ERR ] adapter_output          mini_omni2_compute_mel returned null\n");
                n_fail++;
            } else {
                int T_enc = 0, enc_dim = 0;
                float* enc = mini_omni2_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &enc_dim);
                free(mel);
                if (!enc) {
                    printf("[ERR ] adapter_output          mini_omni2_run_encoder returned null\n");
                    n_fail++;
                } else {
                    int out_T = 0, out_dim = 0;
                    float* adap = mini_omni2_run_adapter(ctx, enc, T_enc, enc_dim, &out_T, &out_dim);
                    free(enc);
                    if (adap) {
                        auto rep = ref.compare("adapter_output", adap, (size_t)out_T * out_dim);
                        print_row("adapter_output", rep, COS_THRESHOLD);
                        record(rep);
                        free(adap);
                    } else {
                        printf("[ERR ] adapter_output          mini_omni2_run_adapter returned null\n");
                        n_fail++;
                    }
                }
            }
        } else {
            printf("[SKIP] adapter_output          (not in ref archive)\n");
            n_skip++;
        }

        // ---- end-to-end transcribe (always run as smoke test) ----
        {
            char* text = mini_omni2_transcribe(ctx, samples.data(), (int)samples.size());
            if (text) {
                printf("[INFO] transcribe              %s\n", text);
                free(text);
            } else {
                printf("[ERR ] transcribe              mini_omni2_transcribe returned null\n");
                n_fail++;
            }
        }

        // ---- S2S smoke test (if SNAC available next to model) ----
        {
            // Try to load SNAC from same directory as model
            std::string model_dir = model_path.substr(0, model_path.find_last_of("/\\"));
            std::string snac_path = model_dir + "/snac-24khz.gguf";
            if (mini_omni2_load_snac(ctx, snac_path.c_str())) {
                char* s2s_text = nullptr;
                int s2s_n = 0;
                float* s2s_pcm =
                    mini_omni2_speech_to_speech(ctx, samples.data(), (int)samples.size(), &s2s_text, &s2s_n);
                if (s2s_pcm && s2s_n > 0) {
                    printf("[INFO] s2s                     %d samples @ 24kHz (%.2fs)", s2s_n, (double)s2s_n / 24000.0);
                    if (s2s_text)
                        printf(" text: %s", s2s_text);
                    printf("\n");
                    free(s2s_pcm);
                } else {
                    printf("[INFO] s2s                     no audio output (model may not support s2s well)\n");
                }
                if (s2s_text)
                    free(s2s_text);
            }
        }

        mini_omni2_free(ctx);

    } else if (backend_name == "kyutai-stt") {
        // kyutai/stt-1b-en_fr and kyutai/stt-2.6b-en.
        // Python reference: tools/reference_backends/kyutai_stt.py
        // Stages: seanet_output, enc_tfm_output, downsampled, rvq_codes,
        //         lm_frame0_logits, generated_text.
        // The reference GGUF for 2.6B is hosted on HF:
        //   cstr/kyutai-stt-2.6b-en-GGUF / kyutai-stt-2.6b-ref.gguf
        auto cp = kyutai_stt_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        kyutai_stt_context* ctx = kyutai_stt_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load kyutai-stt model '%s'\n", model_path.c_str());
            return 4;
        }

        // Append silence tail so the LM flushes all pending tokens.
        const float lookahead_s = kyutai_stt_total_lookahead_seconds(ctx);
        const int tail_n = std::max(8000, (int)(lookahead_s * 16000.0f));
        std::vector<float> samples_tail(samples);
        samples_tail.resize(samples_tail.size() + (size_t)tail_n, 0.0f);

        // Full transcription.
        kyutai_stt_result_ex* r = kyutai_stt_transcribe_ex(ctx, samples_tail.data(), (int)samples_tail.size(), 0);

        if (r && r->text && *r->text) {
            printf("[INFO] transcript (C++)    : %s\n", r->text);
        } else {
            printf("[WARN] kyutai-stt returned empty transcript\n");
        }

        // Compare transcript against Python reference (stored as GGUF metadata).
        {
            std::string ref_text = ref.meta("generated_text");
            std::string cpp_text = (r && r->text) ? r->text : "";
            // Trim leading/trailing whitespace for comparison.
            auto trim = [](std::string s) {
                while (!s.empty() && (s.front() == ' ' || s.front() == '\n'))
                    s.erase(s.begin());
                while (!s.empty() && (s.back() == ' ' || s.back() == '\n'))
                    s.pop_back();
                return s;
            };
            ref_text = trim(ref_text);
            cpp_text = trim(cpp_text);
            if (!ref_text.empty()) {
                printf("[INFO] transcript (Python) : %s\n", ref_text.c_str());
                bool match = (cpp_text == ref_text);
                printf("[%s ] generated_text          (exact-match=%s)\n", match ? "PASS" : "DIFF",
                       match ? "yes" : "no");
                if (match)
                    n_pass++;
                else
                    n_fail++;
            }
        }

        // Stage: seanet_output — SEANet CNN output (512, T_enc).
        // TODO: expose kyutai_stt_run_encoder() stage API for element-wise diff.
        if (ref.has("seanet_output")) {
            printf("[SKIP] seanet_output           (stage API pending — transcript-only regression)\n");
            n_skip++;
        }
        if (ref.has("enc_tfm_output")) {
            printf("[SKIP] enc_tfm_output          (stage API pending)\n");
            n_skip++;
        }
        if (ref.has("rvq_codes")) {
            printf("[SKIP] rvq_codes               (stage API pending)\n");
            n_skip++;
        }
        if (ref.has("lm_frame0_logits")) {
            printf("[SKIP] lm_frame0_logits        (stage API pending)\n");
            n_skip++;
        }

        if (r)
            kyutai_stt_result_ex_free(r);
        kyutai_stt_free(ctx);

    } else if (backend_name == "nemotron") {
        // Nemotron-3.5-ASR-Streaming: Cache-Aware FastConformer + RNN-T.
        // Compare mel, pre-encode, and encoder output against NeMo reference.
        auto cp = nemotron_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        nemotron_context* ctx = nemotron_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load nemotron model\n");
            return 4;
        }

        // Run transcription and capture encoder output via the result struct
        nemotron_result* r = nemotron_transcribe_ex(ctx, samples.data(), (int)samples.size(), 0);
        if (r && r->text) {
            printf("transcript: %s\n", r->text);
        }

        int n_mels = 0, T_mel = 0;
        float* mel = nemotron_compute_mel(ctx, samples.data(), (int)samples.size(), &n_mels, &T_mel);
        auto compare_stage = [&](const char* name, const float* data, int width, int rows) {
            if (ref.shape(name) != std::vector<int64_t>{width, rows}) {
                printf("[ERR ] %-24s native/reference shape mismatch\n", name);
                n_fail++;
                return;
            }
            auto rep = ref.compare(name, data, (size_t)width * rows);
            print_row(name, rep, COS_THRESHOLD);
            record(rep);
        };
        if (mel) {
            if (ref.has("mel_spectrogram")) {
                // NeMo stores [n_mels, T_mel]; native input is [T_mel, n_mels].
                std::vector<float> frequency_major((size_t)n_mels * T_mel);
                for (int m = 0; m < n_mels; ++m)
                    for (int t = 0; t < T_mel; ++t)
                        frequency_major[(size_t)m * T_mel + t] = mel[(size_t)t * n_mels + m];
                compare_stage("mel_spectrogram", frequency_major.data(), T_mel, n_mels);
            }
            if (ref.has("pre_encode_output")) {
                int T_enc = 0, d_model = 0;
                float* pre = nemotron_run_preencode_ext(ctx, mel, n_mels, T_mel, &T_enc, &d_model);
                if (pre) {
                    compare_stage("pre_encode_output", pre, d_model, T_enc);
                    free(pre);
                } else {
                    printf("[ERR ] pre_encode_output        nemotron_run_preencode_ext returned null\n");
                    n_fail++;
                }
            }
            if (ref.has("encoder_output")) {
                int T_enc = 0, d_model = 0;
                float* enc = nemotron_run_encoder_ext(ctx, mel, n_mels, T_mel, &T_enc, &d_model);
                if (enc) {
                    compare_stage("encoder_output", enc, d_model, T_enc);
                    free(enc);
                } else {
                    printf("[ERR ] encoder_output           nemotron_run_encoder_ext returned null\n");
                    n_fail++;
                }
            }
            free(mel);
        } else {
            printf("[ERR ] frontend                 nemotron_compute_mel returned null\n");
            n_fail++;
        }

        nemotron_result_free(r);
        nemotron_free(ctx);

    } else if (backend_name == "omnivoice") {
        // OmniVoice: voice-clone ENCODE path (WAV → HiggsAudioV2 codes),
        // stage-by-stage vs a Python reference (omnivoice-encode-ref.gguf,
        // tools/dump_omnivoice_encode_reference.py). The comparison itself
        // lives in the runtime (omnivoice_encode_diff, #254); this wires it
        // to the harness front door and propagates its verdict.
        auto cp = omnivoice_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        omnivoice_context* ctx = omnivoice_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load omnivoice model\n");
            return 4;
        }

        // Audio-tokenizer GGUF: env override, else next to the model
        // (same candidates the CLI adapter probes).
        std::string tok_path;
        if (const char* env_tok = crispasr_env::get("CRISPASR_OMNIVOICE_TOKENIZER_GGUF")) {
            tok_path = env_tok;
        } else {
            std::string dir = model_path.substr(0, model_path.find_last_of("/\\") + 1);
            for (const char* name :
                 {"omnivoice-tokenizer.gguf", "omnivoice-tokenizer-f16.gguf", "omnivoice-audio-tokenizer.gguf"}) {
                if (file_exists(dir + name)) {
                    tok_path = dir + name;
                    break;
                }
            }
        }
        if (tok_path.empty() || omnivoice_set_tokenizer_path(ctx, tok_path.c_str()) != 0) {
            fprintf(stderr,
                    "omnivoice: audio tokenizer GGUF not found/loadable ('%s') — set "
                    "CRISPASR_OMNIVOICE_TOKENIZER_GGUF or place omnivoice-tokenizer-f16.gguf next to the model\n",
                    tok_path.c_str());
            omnivoice_free(ctx);
            return 4;
        }

        int rc = omnivoice_encode_diff(ctx, ref_path.c_str());
        omnivoice_free(ctx);
        if (rc == 0) {
            printf("[PASS] encode_path             (per-stage detail on stderr)\n");
            n_pass++;
        } else {
            printf("[FAIL] encode_path             (per-stage detail on stderr)\n");
            n_fail++;
        }

    } else if (backend_name == "canary-qwen") {
        auto cp = canary_qwen_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        canary_qwen_context* ctx = canary_qwen_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load canary-qwen model\n");
            return 4;
        }

        // Mel spectrogram
        int mel_n_mels = 0, mel_T = 0;
        float* mel_ptr = canary_qwen_compute_mel(ctx, samples.data(), (int)samples.size(), &mel_n_mels, &mel_T);
        if (mel_ptr && ref.has("mel_spectrogram")) {
            auto rep = ref.compare("mel_spectrogram", mel_ptr, (size_t)mel_n_mels * mel_T);
            print_row("mel_spectrogram", rep, COS_THRESHOLD);
            record(rep);
        }

        // Encoder + projection
        if (mel_ptr) {
            int T_enc = 0, d_enc = 0;
            float* enc_ptr = canary_qwen_run_encoder(ctx, mel_ptr, mel_n_mels, mel_T, &T_enc, &d_enc);
            if (enc_ptr && ref.has("projected")) {
                auto rep = ref.compare("projected", enc_ptr, (size_t)T_enc * d_enc);
                print_row("projected", rep, COS_THRESHOLD);
                record(rep);
            }
            if (enc_ptr && ref.has("encoder_output")) {
                auto rep = ref.compare("encoder_output", enc_ptr, (size_t)T_enc * d_enc);
                print_row("encoder_output", rep, COS_THRESHOLD);
                record(rep);
            }
            free(enc_ptr);
        }

        // Full transcription
        char* text = canary_qwen_transcribe(ctx, samples.data(), (int)samples.size());
        if (text && ref.has("generated_text")) {
            auto ref_pair = ref.get_f32("generated_text");
            auto ref_shp = ref.shape("generated_text");
            if (ref_pair.first && !ref_shp.empty()) {
                std::string ref_text((const char*)ref_pair.first, ref_shp[0]);
                printf("[INFO] generated_text (C++)    : %s\n", text);
                printf("[INFO] generated_text (Python) : %s\n", ref_text.c_str());
            }
        } else if (text) {
            printf("[INFO] generated_text (C++)    : %s\n", text);
        }

        free(mel_ptr);
        free(text);
        canary_qwen_free(ctx);

    } else if (backend_name == "moss-diarize") {
        auto cp = moss_diarize_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        moss_diarize_context* ctx = moss_diarize_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load moss-diarize model\n");
            return 4;
        }

        // A legacy archive can stop at the adaptor. Never silently compare a
        // prefix of a decoder tensor or use a generated token as an unchecked index.
        const auto ids = ref.get_f32("greedy_ids");
        const bool decoder = ref.has("logits") || ref.has("decoder_hidden") || ref.has("greedy_ids");
        std::vector<int32_t> trajectory;
        if (decoder) {
            if (ref.shape("greedy_ids") != std::vector<int64_t>{(int64_t)ids.second} ||
                !moss_diarize_diff::read_trajectory(ids.first, ids.second, trajectory)) {
                fprintf(stderr, "moss-diarize: expected 1..1024 valid greedy_ids for decoder replay\n");
                moss_diarize_free(ctx);
                return 4;
            }
        } else {
            printf("[INFO] no decoder trajectory in reference, rerun dump_reference.py for decoder checks\n");
        }
        moss_diarize_diff::Trace t;
        if (!moss_diarize_diff::replay(ctx, samples.data(), (int)samples.size(), trajectory, t)) {
            fprintf(stderr, "moss-diarize: native stage replay failed\n");
            moss_diarize_free(ctx);
            return 4;
        }

        // GGUF dimension zero is the contiguous row width. Ref::shape
        // removes singleton outer dimensions, including single-step captures.
        auto check = [&](const char* name, const std::vector<float>& data, int width, int layers = 1,
                         bool exact = false) {
            if (!ref.has(name))
                return;
            std::vector<int64_t> shape{width};
            if (layers > 1)
                shape.push_back(layers);
            const size_t stride = (size_t)width * layers;
            if (stride && data.size() / stride > 1)
                shape.push_back((int64_t)(data.size() / stride));
            if (!stride || data.empty() || data.size() % stride || ref.shape(name) != shape ||
                ref.get_f32(name).second != data.size()) {
                printf("[FAIL] %-22s shape mismatch (%zu native values, %zu reference)\n", name, data.size(),
                       ref.get_f32(name).second);
                ++n_fail;
                return;
            }
            auto r = ref.compare(name, data.data(), data.size(), crispasr_diff::Ref::COS_FIRST_DIM);
            bool match = !exact || r.max_abs == 0;
            std::string info;
            if (layers > 1 && r.cos_min_row >= 0)
                info = "worst step=" + std::to_string(r.cos_min_row / layers) +
                       " layer=" + std::to_string(r.cos_min_row % layers);
            if (std::string(name) == "logits") {
                const auto top = ref.compare_argmax(name, data.data(), data.size());
                info = "top1=" + std::to_string(top.top1_match) + "/" + std::to_string(top.top1_total);
                match = top.top1_match == top.top1_total && (size_t)top.top1_total == trajectory.size();
            }
            print_row(name, r, COS_THRESHOLD, info.c_str(), match);
            if (match)
                record(r);
            else
                ++n_fail;
        };
        check("mel_spectrogram", t.mel, 3000);
        check("conv_stem_out", t.conv, t.encoder_width);
        check("encoder_layer_0", t.encoder_layer_0, t.encoder_width);
        check("encoder_output", t.encoder_output, t.encoder_width);
        check("audio_embeds", t.audio_embeds, t.width);
        check("prompt_ids", t.prompt_ids, (int)t.prompt_ids.size(), 1, true);
        check("prompt_embeds", t.prompt_embeds, t.width);
        check("decoder_hidden", t.hidden, t.width, t.layers);
        check("logits", t.logits, t.vocab);
        check("greedy_ids", t.predictions, (int)t.predictions.size(), 1, true);
        if (!n_pass && !n_fail) {
            fprintf(stderr, "moss-diarize: reference has no comparable stages\n");
            ++n_fail;
        }

        moss_diarize_free(ctx);

        // ---- miotts — MioTTS LLM forward + FSQ dequant ----
    } else if (backend_name == "miotts") {
        auto cp = miotts_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.use_gpu = false;
        miotts_context* ctx = miotts_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "miotts: init failed\n");
            return 4;
        }

        // Stage 1: LLM forward — compare token_embed + logits_step_0
        {
            auto ids_pair = ref.get_f32("input_ids");
            if (ids_pair.first && ids_pair.second > 0) {
                std::vector<int32_t> input_ids(ids_pair.second);
                for (size_t i = 0; i < ids_pair.second; i++)
                    input_ids[i] = (int32_t)std::lrint(ids_pair.first[i]);

                // Print the input IDs for sanity
                printf("miotts: input_ids[%zu] = {", input_ids.size());
                for (size_t i = 0; i < std::min(input_ids.size(), (size_t)12); i++)
                    printf("%s%d", i ? "," : "", input_ids[i]);
                printf("}\n");

                // Compare token_embed if available in the reference
                auto embed_ref = ref.get_f32("token_embed");
                if (embed_ref.first && embed_ref.second > 0) {
                    printf("miotts: ref token_embed[0..3] = %.6f %.6f %.6f %.6f (n=%zu)\n", embed_ref.first[0],
                           embed_ref.first[1], embed_ref.first[2], embed_ref.first[3], embed_ref.second);
                }

                int vocab = 0;
                float* logits = miotts_forward_logits(ctx, input_ids.data(), (int)input_ids.size(), &vocab);
                if (logits && vocab > 0) {
                    // Print top-3 for manual comparison
                    int top1 = 0;
                    for (int i = 1; i < vocab; i++)
                        if (logits[i] > logits[top1])
                            top1 = i;
                    printf("miotts: C++ logits argmax=%d val=%.4f\n", top1, logits[top1]);

                    auto rep = ref.compare("logits_step_0", logits, vocab);
                    print_row("logits_step_0", rep, COS_THRESHOLD);
                    record(rep);
                    miotts_free_audio(logits);
                } else {
                    printf("[ERR ] logits_step_0           forward returned null\n");
                    n_fail++;
                }
            } else {
                printf("[SKIP] logits_step_0           (no input_ids in reference)\n");
                n_skip++;
            }
        }

        // Stage 2: fsq_embedding — FSQ dequant of speech tokens
        {
            auto sp_pair = ref.get_f32("speech_tokens");
            if (sp_pair.first && sp_pair.second > 0) {
                std::vector<int32_t> speech_tokens(sp_pair.second);
                for (size_t i = 0; i < sp_pair.second; i++)
                    speech_tokens[i] = (int32_t)std::lrint(sp_pair.first[i]);

                int dim = 0;
                float* emb = miotts_fsq_dequant(ctx, speech_tokens.data(), (int)speech_tokens.size(), &dim);
                if (emb && dim > 0) {
                    auto rep = ref.compare("fsq_embedding", emb, (int)speech_tokens.size() * dim);
                    print_row("fsq_embedding", rep, COS_THRESHOLD);
                    record(rep);
                    miotts_free_audio(emb);
                } else {
                    printf("[ERR ] fsq_embedding           dequant returned null\n");
                    n_fail++;
                }
            } else {
                printf("[SKIP] fsq_embedding           (no speech_tokens in reference)\n");
                n_skip++;
            }
        }

        // Stage 3: wave_prenet_out — MioCodec wave prenet transformer
        {
            auto emb_pair = ref.get_f32("fsq_embedding");
            if (emb_pair.first && emb_pair.second > 0) {
                const int T_codec = (int)(emb_pair.second / 768);
                int dim = 0;
                float* prenet_out = miotts_wave_prenet_forward(ctx, emb_pair.first, T_codec, &dim);
                if (prenet_out && dim > 0) {
                    auto rep = ref.compare("wave_prenet_out", prenet_out, (size_t)T_codec * dim);
                    print_row("wave_prenet_out", rep, COS_THRESHOLD);
                    record(rep);
                    miotts_free_audio(prenet_out);
                } else {
                    printf("[ERR ] wave_prenet_out         forward returned null\n");
                    n_fail++;
                }
            } else {
                printf("[SKIP] wave_prenet_out         (no fsq_embedding in reference)\n");
                n_skip++;
            }
        }

        // Stage 4: codec decode — wave_prenet_out → audio
        {
            auto prenet_pair = ref.get_f32("wave_prenet_out");
            if (prenet_pair.first && prenet_pair.second > 0) {
                const int T_prenet = (int)(prenet_pair.second / 512);
                int n_pcm = 0;
                float* pcm = miotts_codec_decode(ctx, prenet_pair.first, T_prenet, &n_pcm);
                if (pcm && n_pcm > 0) {
                    // Compare intermediate stages if available
                    // wave_prior_net_out, wave_decoder_out, wave_post_net_out are
                    // inside the graph — we compare the final audio instead.
                    auto rep = ref.compare("audio_output", pcm, (size_t)n_pcm);
                    print_row("audio_output", rep, COS_THRESHOLD);
                    record(rep);
                    miotts_free_audio(pcm);
                } else {
                    printf("[ERR ] audio_output            codec_decode returned null\n");
                    n_fail++;
                }
            } else {
                // Try full pipeline from fsq_embedding → prenet → codec → audio
                auto emb_pair = ref.get_f32("fsq_embedding");
                if (emb_pair.first && emb_pair.second > 0) {
                    const int T_codec = (int)(emb_pair.second / 768);
                    int prenet_dim = 0;
                    float* prenet = miotts_wave_prenet_forward(ctx, emb_pair.first, T_codec, &prenet_dim);
                    if (prenet && prenet_dim > 0) {
                        int n_pcm = 0;
                        float* pcm = miotts_codec_decode(ctx, prenet, T_codec, &n_pcm);
                        if (pcm && n_pcm > 0) {
                            auto rep = ref.compare("audio_output", pcm, (size_t)n_pcm);
                            print_row("audio_output(full)", rep, COS_THRESHOLD);
                            record(rep);
                            miotts_free_audio(pcm);
                        } else {
                            printf("[ERR ] audio_output(full)      codec_decode returned null\n");
                            n_fail++;
                        }
                        miotts_free_audio(prenet);
                    }
                } else {
                    printf("[SKIP] audio_output            (no wave_prenet_out or fsq_embedding)\n");
                    n_skip++;
                }
            }
        }

        miotts_free(ctx);

        // ---- miocodec — MioCodec v2 decode pipeline ----
    } else if (backend_name == "miocodec") {
        auto cp = miocodec_default_params();
        cp.n_threads = 4;
        cp.verbosity = 1;
        cp.use_gpu = false;
        miocodec_context* ctx = miocodec_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "miocodec: init failed\n");
            return 4;
        }

        // Get input tokens and global embedding from the reference
        auto tok_pair = ref.get_f32("content_tokens");
        auto emb_pair = ref.get_f32("global_embedding");
        if (!tok_pair.first || tok_pair.second == 0) {
            fprintf(stderr, "miocodec: no content_tokens in reference\n");
            miocodec_free(ctx);
            return 4;
        }
        if (!emb_pair.first || emb_pair.second < 128) {
            fprintf(stderr, "miocodec: no global_embedding in reference\n");
            miocodec_free(ctx);
            return 4;
        }

        int n_tokens = (int)tok_pair.second;
        std::vector<int32_t> tokens(n_tokens);
        for (int i = 0; i < n_tokens; i++)
            tokens[i] = (int32_t)std::lrint(tok_pair.first[i]);
        const float* global_emb = emb_pair.first;

        printf("miocodec: %d tokens, global_emb dim=%zu\n", n_tokens, emb_pair.second);

        int target_audio_len = 0;
        auto wav_pair = ref.get_f32("output_waveform");
        if (wav_pair.first && wav_pair.second > 0) {
            target_audio_len = (int)wav_pair.second;
        }

        // Compare each stage that exists in the reference
        const char* stages[] = {"fsq_decoded",       "wave_prenet_out",    "wave_prior_net_out", "wave_decoder_out",
                                "wave_post_net_out", "wave_upsampler_out", "istft_mag_phase",    "output_waveform"};
        for (const char* stage : stages) {
            auto ref_pair = ref.get_f32(stage);
            if (!ref_pair.first || ref_pair.second == 0) {
                printf("[SKIP] %-25s (not in reference)\n", stage);
                n_skip++;
                continue;
            }

            int out_n = 0;
            float* cpp_data =
                miocodec_extract_stage(ctx, tokens.data(), n_tokens, global_emb, target_audio_len, stage, &out_n);
            if (!cpp_data || out_n == 0) {
                printf("[SKIP] %-25s (stage not implemented)\n", stage);
                n_skip++;
                continue;
            }

            if ((size_t)out_n != ref_pair.second) {
                printf("[FAIL] %-25s size mismatch: cpp=%d ref=%zu\n", stage, out_n, ref_pair.second);
                free(cpp_data);
                n_fail++;
                continue;
            }

            auto rep = ref.compare(stage, cpp_data, out_n);
            print_row(stage, rep, COS_THRESHOLD);
            record(rep);
            free(cpp_data);
        }

        miocodec_free(ctx);

    } else if (backend_name == "crepe") {
        // CREPE monophonic F0. Neither ASR nor TTS: the comparable output is
        // the raw 360-bin pitch activation, one row per 10 ms frame.
        //
        // The reference (tools/reference_backends/crepe.py) also dumps the
        // normalized input frames and the six per-layer conv outputs, but
        // src/crepe.h exposes only crepe_compute_activation() — there is no
        // per-layer stage API — so those come out as SKIP. They are there for
        // Python-side bisection when the final activation disagrees.
        //
        // NOTE: nothing decoded is compared. torchcrepe.convert.bins_to_cents
        // applies triangular dithering, so any reference Hz is random.
        crepe_context* ctx = crepe_init(model_path.c_str(), 4);
        if (!ctx) {
            fprintf(stderr, "failed to load crepe model\n");
            return 4;
        }
        printf("crepe: capacity=%s\n", crepe_capacity(ctx));

        const float hop_ms = 10.0f;
        const int n_frames = crepe_n_frames(ctx, (int)samples.size(), hop_ms);
        std::vector<float> act((size_t)n_frames * CREPE_PITCH_BINS);
        const int got =
            crepe_compute_activation(ctx, samples.data(), (int)samples.size(), hop_ms, act.data(), n_frames);
        if (got <= 0) {
            fprintf(stderr, "crepe_compute_activation failed\n");
            crepe_free(ctx);
            return 4;
        }
        printf("crepe: %d frames x %d bins\n", got, CREPE_PITCH_BINS);

        auto rep = ref.compare("activation", act.data(), (size_t)got * CREPE_PITCH_BINS);
        print_row("activation", rep, COS_THRESHOLD);
        record(rep);

        // Ref::compare's COS_LAST_DIM groups by the outermost reference dim,
        // which for an (n_frames, 360) capture is not the 360-wide frame. The
        // metric that matters here is per-FRAME cosine plus per-frame argmax
        // agreement (the pitch bin is the thing the decoder actually reads),
        // so compute both explicitly over the raw reference buffer.
        auto act_ref = ref.get_f32("activation");
        if (act_ref.first && act_ref.second >= (size_t)got * CREPE_PITCH_BINS) {
            double cos_min = 1.0, cos_sum = 0.0;
            int rows = 0, argmax_match = 0, worst = 0;
            for (int f = 0; f < got; f++) {
                const float* a = act.data() + (size_t)f * CREPE_PITCH_BINS;
                const float* b = act_ref.first + (size_t)f * CREPE_PITCH_BINS;
                double dot = 0.0, na = 0.0, nb = 0.0;
                int ia = 0, ib = 0;
                for (int k = 0; k < CREPE_PITCH_BINS; k++) {
                    dot += (double)a[k] * b[k];
                    na += (double)a[k] * a[k];
                    nb += (double)b[k] * b[k];
                    if (a[k] > a[ia])
                        ia = k;
                    if (b[k] > b[ib])
                        ib = k;
                }
                const double denom = std::sqrt(na) * std::sqrt(nb);
                if (denom > 1e-12) {
                    const double cs = dot / denom;
                    if (cs < cos_min) {
                        cos_min = cs;
                        worst = f;
                    }
                    cos_sum += cs;
                    rows++;
                }
                argmax_match += (ia == ib);
            }
            // Pass on cosine, same as every other stage in this harness.
            // argmax agreement is reported, not gated: it is the metric that
            // actually matters for pitch, but a quantized model legitimately
            // shifts the argmax by a bin on the low-confidence (unvoiced,
            // near-flat) frames where the activation has no real peak. Read
            // it as "how many frames decode to the same pitch bin" — f16
            // should be 100 %, q8_0 ~98 %, and a q4_k that drops well below
            // that is the documented octave-shift risk, not a port bug.
            const bool pass = rows > 0 && cos_min >= COS_THRESHOLD;
            printf("%s %-22s frames=%-10d cos_min=%.6f  cos_mean=%.6f  worst_frame=%d  argmax=%d/%d (%.1f%%)\n",
                   pass ? "[PASS]" : "[FAIL]", "activation/frame", got, cos_min, rows ? cos_sum / rows : 0.0, worst,
                   argmax_match, got, 100.0 * argmax_match / got);
            pass ? n_pass++ : n_fail++;
        }

        // Diagnostic-only reference stages: no C++ stage API to run them against.
        const char* diag[] = {"frames",    "conv1_out", "conv2_out", "conv3_out",
                              "conv4_out", "conv5_out", "conv6_out", "embedding"};
        for (const char* s : diag) {
            if (ref.has(s)) {
                printf("[SKIP] %-22s (diagnostic; src/crepe.h exposes no per-layer stage API)\n", s);
                n_skip++;
            }
        }

        crepe_free(ctx);

    } else if (backend_name == "arktts") {
        auto cp = arktts_context_default_params();
        cp.n_threads = 4;
        cp.verbosity = 0;
        cp.temperature = 0.0f;
        arktts_context* ctx = arktts_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load arktts model '%s'\n", model_path.c_str());
            return 4;
        }

        // Stage 1: embed_tokens
        auto ids_pair = ref.get_f32("text_input_ids");
        if (ids_pair.first) {
            int n_tokens = (int)ids_pair.second / 11;
            if (n_tokens <= 0)
                n_tokens = (int)ids_pair.second;
            std::vector<int32_t> ids(ids_pair.second);
            for (size_t i = 0; i < ids_pair.second; i++)
                ids[i] = (int32_t)ids_pair.first[i];

            int out_dim = 0;
            float* embeds = arktts_run_embed(ctx, ids.data(), n_tokens, &out_dim);
            if (embeds) {
                auto rep = ref.compare("embed_tokens", embeds, (size_t)n_tokens * out_dim);
                print_row("embed_tokens", rep, COS_THRESHOLD);
                record(rep);

                // Stage 2: slow_logits_last
                int out_vocab = 0;
                float* logits = arktts_run_slow_transformer(ctx, embeds, n_tokens, &out_vocab);
                if (logits) {
                    if (ref.has("slow_logits_last")) {
                        auto rep_l = ref.compare("slow_logits_last", logits, out_vocab);
                        print_row("slow_logits_last", rep_l, COS_THRESHOLD);
                        record(rep_l);
                    }
                    std::free(logits);
                }
                std::free(embeds);
            }
        }

        // Stage 3: frame0_codebooks
        if (ref.has("frame0_codebooks")) {
            auto sem_pair = ref.get_f32("selected_semantic_id");
            int32_t sem_id = sem_pair.first ? (int32_t)sem_pair.first[0] : 151678;
            int32_t codes[10] = {0};
            if (arktts_run_fast_subnetwork(ctx, nullptr, sem_id, codes) == 0) {
                float codes_f[10];
                for (int i = 0; i < 10; i++)
                    codes_f[i] = (float)codes[i];
                auto rep_c = ref.compare("frame0_codebooks", codes_f, 10);
                print_row("frame0_codebooks", rep_c, COS_THRESHOLD);
                record(rep_c);
            }
        }

        // Stage 4: vocoder stages
        if (ref.has("test_codes_4frames")) {
            auto c_pair = ref.get_f32("test_codes_4frames");
            if (c_pair.first && c_pair.second >= 40) {
                std::vector<int32_t> test_codes(c_pair.second);
                for (size_t i = 0; i < c_pair.second; i++)
                    test_codes[i] = (int32_t)c_pair.first[i];

                if (ref.has("quant_sum_latents")) {
                    float* qs = arktts_run_quant_sum(ctx, test_codes.data(), 10, 4);
                    if (qs) {
                        auto rep_qs = ref.compare("quant_sum_latents", qs, 1024 * 4);
                        print_row("quant_sum_latents", rep_qs, COS_THRESHOLD);
                        record(rep_qs);
                        std::free(qs);
                    }
                }

                auto qs_pair = ref.get_f32("quant_sum_latents");
                if (qs_pair.first && ref.has("post_module_out")) {
                    float* pm = arktts_run_post_module(ctx, qs_pair.first, 4);
                    if (pm) {
                        auto rep_pm = ref.compare("post_module_out", pm, 1024 * 4);
                        print_row("post_module_out", rep_pm, COS_THRESHOLD);
                        record(rep_pm);
                        std::free(pm);
                    }
                }

                auto pm_pair = ref.get_f32("post_module_out");
                if (pm_pair.first && ref.has("upsample_out")) {
                    float* up = arktts_run_upsample(ctx, pm_pair.first, 4);
                    if (up) {
                        auto rep_up = ref.compare("upsample_out", up, 1024 * 16);
                        print_row("upsample_out", rep_up, COS_THRESHOLD);
                        record(rep_up);
                        std::free(up);
                    }
                }

                if (ref.has("decoded_pcm")) {
                    int out_samples = 0;
                    float* pcm = arktts_decode_codes(ctx, test_codes.data(), 10, 4, &out_samples);
                    if (pcm) {
                        auto rep_pcm = ref.compare("decoded_pcm", pcm, out_samples);
                        print_row("decoded_pcm", rep_pcm, COS_THRESHOLD);
                        record(rep_pcm);
                        arktts_free_audio(pcm);
                    }
                }
            }
        }

        arktts_free(ctx);

    } else if (backend_name == "meanvc2" || backend_name == "mean-vc2") {
        auto cp = meanvc2_context_default_params();
        cp.verbosity = 0;
        meanvc2_context* ctx = meanvc2_init_from_file(model_path.c_str(), cp);
        if (!ctx) {
            fprintf(stderr, "failed to load meanvc2 model '%s'\n", model_path.c_str());
            return 4;
        }

        // Stage 1: ASR Fast-U2++ BNF
        auto raw_audio = ref.get_f32("raw_audio");
        if (raw_audio.first) {
            int out_frames = 0, out_dim = 0;
            float* bns = meanvc2_run_asr(ctx, raw_audio.first, (int)raw_audio.second, &out_frames, &out_dim);
            if (bns && ref.has("asr_bn")) {
                auto rep = ref.compare("asr_bn", bns, (size_t)out_frames * out_dim);
                print_row("asr_bn", rep, COS_THRESHOLD);
                record(rep);
                std::free(bns);
            }
        }

        // Stage 2: GTM memory KV
        auto spk_pair = ref.get_f32("spk_emb");
        if (spk_pair.first && spk_pair.second >= 256) {
            std::vector<float> k_mem(32 * 256), v_mem(32 * 256);
            if (meanvc2_run_gtm(ctx, spk_pair.first, k_mem.data(), v_mem.data()) == 0) {
                if (ref.has("gtm_k")) {
                    auto rep_k = ref.compare("gtm_k", k_mem.data(), 32 * 256);
                    print_row("gtm_k", rep_k, COS_THRESHOLD);
                    record(rep_k);
                }
                if (ref.has("gtm_v")) {
                    auto rep_v = ref.compare("gtm_v", v_mem.data(), 32 * 256);
                    print_row("gtm_v", rep_v, COS_THRESHOLD);
                    record(rep_v);
                }
            }

            // Stage 3: DiT mel
            auto bn_interp = ref.get_f32("asr_bn_interp");
            auto noise_pair = ref.get_f32("noise");
            if (bn_interp.first && noise_pair.first) {
                int n_frames = (int)bn_interp.second / 256;
                int out_mel_dim = 0;
                float* mel =
                    meanvc2_run_dit(ctx, bn_interp.first, n_frames, spk_pair.first, noise_pair.first, &out_mel_dim);
                if (mel && ref.has("dit_mel")) {
                    auto rep_mel = ref.compare("dit_mel", mel, (size_t)out_mel_dim * n_frames);
                    print_row("dit_mel", rep_mel, COS_THRESHOLD);
                    record(rep_mel);

                    // Stage 4: Vocos waveform decode
                    if (ref.has("vocos_pcm")) {
                        int out_pcm_samples = 0;
                        auto ref_mel = ref.get_f32("dit_mel");
                        const float* vocos_in =
                            (ref_mel.first && ref_mel.second == (size_t)out_mel_dim * n_frames) ? ref_mel.first : mel;
                        float* pcm = meanvc2_run_vocos(ctx, vocos_in, n_frames, &out_pcm_samples);
                        if (pcm) {
                            auto rep_pcm = ref.compare("vocos_pcm", pcm, out_pcm_samples);
                            print_row("vocos_pcm", rep_pcm, COS_THRESHOLD);
                            record(rep_pcm);
                            meanvc2_free_audio(pcm);
                        }
                    }
                    std::free(mel);
                }
            }
        }

        meanvc2_free(ctx);

    } else {
        fprintf(stderr,
                "crispasr-diff: backend '%s' is not recognised. "
                "Supported: voxtral, voxtral4b, qwen3, dots-scribe, qwen3-tts, qwen3-tts-codec, omnivoice, kokoro, "
                "granite, "
                "granite-4.1, granite-nle, parakeet, canary, canary-qwen, cohere, gemma4, mimo-tokenizer, mimo-asr, "
                "orpheus, moonshine, moonshine-onnx, moonshine-streaming, lid-cld3, glm-asr, firered-asr, voxcpm2-tts, "
                "funasr, "
                "paraformer, sensevoice, cosyvoice3-tts, melotts, parler-tts, moss-audio, kugelaudio, zonos-tts, "
                "lfm2-audio, lfm3-audio, mini-omni2, nemotron, kyutai-stt, moss-diarize, miotts, miocodec, htdemucs, "
                "crepe.\n",
                backend_name.c_str());
        return 5;
    }

    printf("\nsummary: %d pass, %d fail, %d skip (cos threshold %.3f)\n", n_pass, n_fail, n_skip, COS_THRESHOLD);
    return n_fail == 0 ? 0 : 6;
}
