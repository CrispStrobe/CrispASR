// piper_tts.cpp — native ggml runtime for rhasspy/piper VITS models.
//
// Architecture (all F32 on CPU, F16/Q4_K for storage):
//   1. TextEncoder: embedding + 6-layer relative-position transformer
//      → mean + log_var (192-d each, split from 384-d proj output)
//   2. StochasticDurationPredictor: DDSConv conditioning + 3 ConvFlow
//      layers with rational quadratic spline transforms → log-durations
//   3. ResidualCouplingFlow (inverse): 4 affine coupling blocks with
//      WaveNet conditioning (4 dilated layers per block) → latent z
//   4. HiFi-GAN decoder: conv_pre + 3 upsample stages + 9 resblocks (high quality: 4 + 12)
//      + conv_post + tanh → 22.05 kHz mono PCM
//
// The implementation uses per-module ggml sub-graphs. Each module builds
// its own graph, computes, and returns CPU-side results. This keeps the
// graph size small and avoids the complexity of stitching data-dependent
// control flow (duration predictor splines) into one monolithic graph.

#include "piper_tts.h"
#include "sano_mms.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "core/rq_spline.h"
#include "core/conv.h"
#include "core/cpu_ops.h" // core_cpu::to_f32 (quantized-safe weight read)
#include "core/cpu_packed_conv1d.h"
#include "core/env_gate.h"
#include "core/espeak_clauses.h"
#include "core/g2p_en.h"
#include "core/gguf_loader.h"
#include "core/gpu_backend_pref.h" // crispasr_init_gpu_backend (#214)
#include "core/crispasr_env.h"
#include "core/written_quantities.h"
#include "phonemizer.h" // strip_espeak_lang_markers (#169)
// G2P dictionaries are fetched through crispasr-core, which piper-tts links.
// Keep this capability explicit: CRISPASR_BUILD describes the shared C ABI and
// is not defined while this standalone backend target is compiled.
#include "crispasr_cache.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
#include "core/ggml_cpu_backend.h"
#include "core/sched_prof.h"

#include "core/cpu_conv1d_op.h"
#include "core/cpu_leaky_relu.h"
#include "core/cpu_gemm.h"
static bool piper_use_scalar() {
    static const bool force_scalar =
        !core_cpu_gemm::available() || crispasr_env::get("CRISPASR_PIPER_FORCE_SCALAR") != nullptr;
    return force_scalar;
}

// ===========================================================================
// Bench instrumentation — `PIPER_TTS_BENCH=1` for per-stage timings.
// ===========================================================================

static bool piper_tts_bench_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = crispasr_env::get("CRISPASR_PIPER_TTS_BENCH");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

struct piper_tts_bench_stage {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit piper_tts_bench_stage(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~piper_tts_bench_stage() {
        if (!piper_tts_bench_enabled())
            return;
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::fprintf(stderr, "  piper_tts_bench: %-22s %.2f ms\n", name, ms);
    }
};

// espeak-ng phonemizer (shared with kokoro.cpp).
// Three modes:
//   1. CRISPASR_HAVE_ESPEAK_NG — build-time linked (GPLv3 binary)
//   2. CRISPASR_ESPEAK_DLOPEN  — dlopen at runtime (MIT-clean binary)
//   3. neither                 — popen("espeak-ng ...") subprocess fallback
#ifdef CRISPASR_HAVE_ESPEAK_NG
#include <espeak-ng/speak_lib.h>
#elif defined(CRISPASR_ESPEAK_DLOPEN)
#include "espeak_dlopen.h"
#endif

// ── JSON-lite parser for phoneme_id_map ────────────────────────────
// The phoneme_id_map is stored as a JSON string in GGUF metadata.
// Format: {"_": [0], "^": [1], "$": [2], " ": [3], ...}
// We parse it into a map from UTF-8 char → vector of phoneme IDs.

struct phoneme_map_entry {
    std::string phoneme;  // UTF-8 phoneme character(s)
    std::vector<int> ids; // mapped IDs (usually 1 element)
};

static bool parse_phoneme_id_map(const std::string& json, std::vector<phoneme_map_entry>& out) {
    out.clear();
    // Very simple JSON object parser for {"key": [int, ...], ...}
    size_t pos = json.find('{');
    if (pos == std::string::npos)
        return false;
    pos++;

    while (pos < json.size()) {
        // Skip whitespace
        while (pos < json.size() &&
               (json[pos] == ' ' || json[pos] == '\n' || json[pos] == '\r' || json[pos] == '\t' || json[pos] == ','))
            pos++;
        if (pos >= json.size() || json[pos] == '}')
            break;

        // Parse key string
        if (json[pos] != '"')
            return false;
        pos++;
        std::string key;
        while (pos < json.size() && json[pos] != '"') {
            if (json[pos] == '\\' && pos + 1 < json.size()) {
                pos++;
                if (json[pos] == '"')
                    key += '"';
                else if (json[pos] == '\\')
                    key += '\\';
                else if (json[pos] == 'n')
                    key += '\n';
                else
                    key += json[pos];
            } else {
                key += json[pos];
            }
            pos++;
        }
        if (pos >= json.size())
            return false;
        pos++; // skip closing "

        // Skip : and whitespace
        while (pos < json.size() && (json[pos] == ':' || json[pos] == ' '))
            pos++;

        // Parse array of ints
        if (pos >= json.size() || json[pos] != '[')
            return false;
        pos++;
        std::vector<int> ids;
        while (pos < json.size() && json[pos] != ']') {
            while (pos < json.size() && (json[pos] == ' ' || json[pos] == ','))
                pos++;
            if (pos >= json.size() || json[pos] == ']')
                break;
            int val = 0;
            bool neg = false;
            if (json[pos] == '-') {
                neg = true;
                pos++;
            }
            while (pos < json.size() && json[pos] >= '0' && json[pos] <= '9') {
                val = val * 10 + (json[pos] - '0');
                pos++;
            }
            ids.push_back(neg ? -val : val);
        }
        if (pos < json.size())
            pos++; // skip ]

        out.push_back({key, ids});
    }
    return true;
}

// ── Phoneme encoding ───────────────────────────────────────────────

// Piper decomposes the phonemes: "ç" is "c" and a cedilla. Its map has an id for "ç" as well, which no voice saw in
// training.
static std::string decomposed(const std::string& ipa) {
    static const struct {
        const char* one;
        const char* two;
    } pairs[] = {{"ç", "c\u0327"}, {"ã", "a\u0303"}, {"ẽ", "e\u0303"}, {"ĩ", "i\u0303"},
                 {"õ", "o\u0303"}, {"ũ", "u\u0303"}, {"ỹ", "y\u0303"}, {"ñ", "n\u0303"}};
    std::string out = ipa;
    for (const auto& p : pairs)
        for (size_t at = 0; (at = out.find(p.one, at)) != std::string::npos; at += strlen(p.two))
            out.replace(at, strlen(p.one), p.two);
    return out;
}

static std::vector<int64_t> encode_phonemes(const std::string& ipa, const std::vector<phoneme_map_entry>& pmap,
                                            bool mms, bool nano) {
    const std::string ipa_text = mms ? ipa : decomposed(ipa);
    // Build a lookup from phoneme string to id list
    // Try longest match first (some phonemes are multi-byte UTF-8)
    std::vector<int64_t> ids;
    if (!mms)
        ids.push_back(1);          // BOS = ^
    ids.push_back(nano ? 121 : 0); // Nano BOS or Piper PAD

    size_t pos = 0;
    while (pos < ipa_text.size()) {
        // Try to find the longest matching phoneme
        bool found = false;
        for (int len = mms ? 8 : 4; len >= 1; len--) {
            if (pos + len > ipa_text.size())
                continue;
            std::string candidate = ipa_text.substr(pos, len);
            for (const auto& entry : pmap) {
                if (entry.phoneme == candidate) {
                    for (int id : entry.ids) {
                        ids.push_back(id);
                    }
                    if (!nano)
                        ids.push_back(0); // PAD between phonemes (intersperse)
                    pos += len;
                    found = true;
                    break;
                }
            }
            if (found)
                break;
        }
        if (!found) {
            // Skip unknown character
            // Advance by one UTF-8 character
            unsigned char c = (unsigned char)ipa_text[pos];
            if (c < 0x80)
                pos += 1;
            else if (c < 0xE0)
                pos += 2;
            else if (c < 0xF0)
                pos += 3;
            else
                pos += 4;
            if (pos > ipa_text.size())
                pos = ipa_text.size();
        }
    }
    if (!mms)
        ids.push_back(2); // EOS = $
    if (nano)
        ids.push_back(122);
    return ids;
}

// ── espeak-ng phonemizer ───────────────────────────────────────────

static std::mutex g_piper_espeak_mu;
static bool g_piper_espeak_inited = false;
static bool g_piper_espeak_init_failed = false;

// Shared popen helper (used by popen fallback and piper_tts_has_espeak).
#ifdef _WIN32
#define piper_popen _popen
#define piper_pclose _pclose
#else
#define piper_popen popen
#define piper_pclose pclose
#endif

// The voices were trained with the marks that end clauses. CRISPASR_PIPER_PUNCT=0 leaves them out.
static bool with_punctuation() {
    static const bool on = !core_env::explicitly_off("CRISPASR_PIPER_PUNCT");
    return on;
}

// Try in-process phonemization via linked or dlopen'd libespeak-ng.
// Returns true if successful, false to fall through to popen.
static bool phonemize_espeak_lib(const std::string& voice, const std::string& text, std::string& out) {
#if defined(CRISPASR_HAVE_ESPEAK_NG)
    // Build-time linked (GPLv3 binary).
    std::lock_guard<std::mutex> g(g_piper_espeak_mu);
    if (g_piper_espeak_init_failed)
        return false;
    if (!g_piper_espeak_inited) {
        const char* data_path = getenv("CRISPASR_ESPEAK_DATA_PATH");
        int sr = espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, data_path,
                                   espeakINITIALIZE_PHONEME_IPA | espeakINITIALIZE_DONT_EXIT);
        if (sr < 0) {
            fprintf(stderr, "piper_tts: espeak_Initialize failed (rc=%d)\n", sr);
            g_piper_espeak_init_failed = true;
            return false;
        }
        g_piper_espeak_inited = true;
    }
    // Without a voice espeak crashes on the first text.
    if (espeak_SetVoiceByName(voice.c_str()) != EE_OK &&
        espeak_SetVoiceByName(crispasr::espeak_base_language(voice).c_str()) != EE_OK)
        return false;
    out.clear();
    const char* tp = text.c_str();
    while (tp && *tp) {
        const char* const clause = tp;
        const char* phon = espeak_TextToPhonemes((const void**)&tp, espeakCHARS_UTF8, 0x02);
        const char* const end = tp ? tp : text.c_str() + text.size();
        if (phon)
            core_espeak::add_clause(out, phon, with_punctuation() ? core_espeak::clause_mark(clause, end, !*end) : 0);
    }
    return !out.empty();
#elif defined(CRISPASR_ESPEAK_DLOPEN)
    // Runtime dlopen (MIT-clean binary).
    std::lock_guard<std::mutex> g(g_piper_espeak_mu);
    if (g_piper_espeak_init_failed)
        return false;

    auto& dl = espeak_dl_get();
    if (!g_piper_espeak_inited) {
        if (!dl.load()) {
            // dlopen failed — fall through to popen
            return false;
        }
        const char* data_path = getenv("CRISPASR_ESPEAK_DATA_PATH");
        int sr = dl.Initialize(CRISPASR_ESPEAK_AUDIO_OUTPUT_SYNCHRONOUS, 0, data_path,
                               CRISPASR_ESPEAK_INITIALIZE_PHONEME_IPA | CRISPASR_ESPEAK_INITIALIZE_DONT_EXIT);
        if (sr < 0) {
            fprintf(stderr, "piper_tts: espeak_Initialize failed (rc=%d)\n", sr);
            g_piper_espeak_init_failed = true;
            return false;
        }
        g_piper_espeak_inited = true;
    }
    if (!dl.loaded)
        return false;
    // Without a voice espeak crashes on the first text.
    if (dl.SetVoiceByName(voice.c_str()) != 0 && dl.SetVoiceByName(crispasr::espeak_base_language(voice).c_str()) != 0)
        return false;
    out.clear();
    const char* tp = text.c_str();
    while (tp && *tp) {
        const char* const clause = tp;
        const char* phon = dl.TextToPhonemes((const void**)&tp, CRISPASR_ESPEAK_CHARS_UTF8, 0x02);
        const char* const end = tp ? tp : text.c_str() + text.size();
        if (phon)
            core_espeak::add_clause(out, phon, with_punctuation() ? core_espeak::clause_mark(clause, end, !*end) : 0);
    }
    return !out.empty();
#else
    (void)voice;
    (void)text;
    (void)out;
    return false;
#endif
}

// Built-in English G2P (LTS rules + optional CMUdict). MIT-licensed,
// zero external dependencies. Used as final fallback when espeak-ng
// is not available. Produces IPA via ARPAbet→IPA conversion.
static std::mutex g_g2p_mu;
static g2p_en::context g_g2p_ctx;
static bool g_g2p_tried = false;
static std::string g_g2p_dict_source; // "olaph", "open-dict", or file path

static void g2p_ensure_espeak_dict() {
    if (g_g2p_ctx.espeak_ipa.loaded)
        return;
    // Try local cache first
    const char* home = getenv("HOME");
    if (!home)
        home = getenv("USERPROFILE");
    if (home) {
        std::string p = std::string(home) + "/.cache/crispasr/espeak_en_us.tsv";
        int n = g2p_en::load_ipa_dict_file(g_g2p_ctx.espeak_ipa, p);
        if (n > 0) {
            fprintf(stderr, "piper_tts: espeak IPA dict loaded (%d entries)\n", n);
            return;
        }
    }
    // Auto-download from HuggingFace through crispasr-core.
    std::string path = crispasr_cache::ensure_cached_file(
        "espeak_en_us.tsv", "https://huggingface.co/datasets/cstr/g2p-dicts/resolve/main/espeak_en_us.tsv",
        /*quiet=*/true, "crispasr", "");
    if (!path.empty()) {
        int n = g2p_en::load_ipa_dict_file(g_g2p_ctx.espeak_ipa, path);
        if (n > 0)
            fprintf(stderr, "piper_tts: espeak IPA dict loaded (%d entries)\n", n);
    }
}

static void g2p_ensure_cmudict() {
    if (g_g2p_ctx.dict.loaded)
        return;

    // If source is a file path (not "olaph"/"open-dict"/empty), load directly
    if (!g_g2p_dict_source.empty() && g_g2p_dict_source != "olaph" && g_g2p_dict_source != "open-dict") {
        if (g2p_en::load_cmudict_file(g_g2p_ctx.dict, g_g2p_dict_source) > 0)
            return;
    }

    // 1. Env var
    const char* env = getenv("CRISPASR_CMUDICT_PATH");
    if (env && *env && g2p_en::load_cmudict_file(g_g2p_ctx.dict, env) > 0)
        return;
    // 2. Local cache
    const char* home = getenv("HOME");
    if (!home)
        home = getenv("USERPROFILE");
    if (home) {
        std::string base = std::string(home) + "/.cache/crispasr/";
        if (g2p_en::load_cmudict_file(g_g2p_ctx.dict, base + "cmudict.dict") > 0)
            return;
    }
    // 3. Auto-download from HuggingFace through crispasr-core.
    std::string path = crispasr_cache::ensure_cached_file(
        "cmudict.dict", "https://huggingface.co/datasets/cstr/g2p-dicts/resolve/main/cmudict.dict",
        /*quiet=*/true, "crispasr", "");
    if (!path.empty())
        g2p_en::load_cmudict_file(g_g2p_ctx.dict, path);
}

// The built-in phonemizers keep more marks than espeak: quotes and brackets go, and "?!" is "?".
static void as_espeak_marks(std::string& ipa) {
    static const char* const quotes[] = {"“", "”", "„", "«", "»", "\"", "(", ")", "[", "]"};
    for (const char* q : quotes)
        for (size_t at = 0; (at = ipa.find(q, at)) != std::string::npos;)
            ipa.erase(at, strlen(q));
    std::string kept;
    for (const char c : ipa) {
        const bool mark = strchr(".,;:!?", c) && c;
        const char before = kept.empty() ? ' ' : kept.back();
        if ((c == ' ' && before == ' ') || (mark && (kept.empty() || strchr(".,;:!?", before))))
            continue;
        if (mark && before == ' ')
            kept.pop_back();
        kept += c;
    }
    while (!kept.empty() && kept.back() == ' ')
        kept.pop_back();
    ipa = std::move(kept);
}

static bool phonemize_builtin(const std::string& voice, const std::string& input, std::string& out) {
    std::string text = input; // a dash separates like a semicolon
    for (const char* dash : {" – ", " — ", " - "})
        for (size_t at = 0; (at = text.find(dash, at)) != std::string::npos;)
            text.replace(at, strlen(dash), "; ");
    // This whole function is the tier BELOW espeak (see phonemize_espeak). German, French, Spanish and Russian go
    // through crispasr-core's phonemizers, because those own the dictionaries and their auto-download. A local
    // context would give the letter-to-sound rules only: no stress, and wrong vowels.
    const char* const language = crispasr::builtin_g2p_language(voice);
    if (language && strcmp(language, "en") != 0) {
        const std::string l = language;
        const bool punct = with_punctuation();
        const bool ok = l == "de"   ? crispasr::phonemize_builtin_de(l, text, out, punct)
                        : l == "fr" ? crispasr::phonemize_builtin_fr(l, text, out, punct)
                        : l == "es" ? crispasr::phonemize_builtin_es(l, text, out, punct)
                                    : crispasr::phonemize_builtin_ru(l, text, out, punct);
        as_espeak_marks(out);
        return ok && !out.empty();
    }
    if (!language) {
        static std::once_flag once;
        std::call_once(once, [&] {
            fprintf(stderr, "piper_tts: without espeak-ng this voice (%s) is read by the rules of English\n",
                    voice.c_str());
        });
    }
    // English: LTS + CMUdict (always available)
    {
        std::lock_guard<std::mutex> g(g_g2p_mu);
        if (!g_g2p_tried) {
            g_g2p_tried = true;
            g2p_ensure_espeak_dict();
            g2p_ensure_cmudict();
        }
    }
    g2p_en::style style;
    style.emit_punctuation = with_punctuation();
    style.sentence_forms = !core_env::explicitly_off("CRISPASR_G2P_SENTENCE");
    out = g2p_en::text_to_ipa(g_g2p_ctx, core_quantities::read(text, voice), style);
    as_espeak_marks(out);
    return !out.empty();
}

static bool phonemize_espeak(const std::string& voice, const std::string& input, std::string& out) {
    const std::string text = core_symbols::without_markup(input); // espeak says "asterisk"
    // Try in-process espeak first, then popen, then built-in G2P.
    if (phonemize_espeak_lib(voice, text, out)) {
        crispasr::clean_espeak_ipa(out, voice); // #169
        return true;
    }
    if (crispasr::phonemize_espeak_popen(voice, text, out, with_punctuation()))
        return true;
    return phonemize_builtin(voice, text, out);
}

// ── Hparams ────────────────────────────────────────────────────────

struct piper_hparams {
    bool mms = false;
    bool nano = false;
    uint32_t hidden_channels = 192;
    uint32_t inter_channels = 192;
    uint32_t filter_channels = 768;
    uint32_t n_heads = 2;
    uint32_t head_dim = 96;
    uint32_t n_layers_enc = 6;
    uint32_t n_flow_blocks = 4;
    uint32_t n_wn_layers = 4;
    uint32_t wn_kernel_size = 5;
    uint32_t n_upsample_stages = 3;
    uint32_t upsample_initial_channel = 256;
    uint32_t num_symbols = 256;
    uint32_t num_speakers = 1;
    std::vector<std::string> speaker_names; // empty, or one for each speaker
    uint32_t sample_rate = 22050;
    uint32_t n_sdp_flows = 3;
    uint32_t sdp_num_bins = 10;
    uint32_t n_sdp_dds_layers = 3;
    uint32_t n_sdp_main_dds_layers = 3;

    float noise_scale = 0.667f;
    float length_scale = 1.0f;
    float noise_w = 0.8f;

    std::string espeak_voice = "en-us";
    std::string phoneme_id_map_json;

    std::vector<uint32_t> upsample_rates;   // e.g. {8, 8, 4}
    std::vector<uint32_t> upsample_kernels; // e.g. {16, 16, 8}
    std::vector<uint32_t> resblock_kernels; // e.g. {3, 5, 7}, read from the weights
};

// ── Weight struct ──────────────────────────────────────────────────

struct piper_enc_layer {
    ggml_tensor* conv_q_w;
    ggml_tensor* conv_q_b;
    ggml_tensor* conv_k_w;
    ggml_tensor* conv_k_b;
    ggml_tensor* conv_v_w;
    ggml_tensor* conv_v_b;
    ggml_tensor* conv_o_w;
    ggml_tensor* conv_o_b;
    ggml_tensor* emb_rel_k; // (1, 2*window+1, head_dim)
    ggml_tensor* emb_rel_v;
    ggml_tensor* norm1_g;
    ggml_tensor* norm1_b;
    ggml_tensor* ffn_c1_w;
    ggml_tensor* ffn_c1_b;
    ggml_tensor* ffn_c2_w;
    ggml_tensor* ffn_c2_b;
    ggml_tensor* norm2_g;
    ggml_tensor* norm2_b;
};

struct piper_dds_conv {
    // DDSConv: n_layers of (depthwise sep conv k=3 + 1x1 conv + layer norms)
    struct layer {
        ggml_tensor* conv_sep_w; // depthwise (channels, 1, 3)
        ggml_tensor* conv_sep_b;
        ggml_tensor* conv_1x1_w; // (channels, channels, 1)
        ggml_tensor* conv_1x1_b;
        ggml_tensor* norm1_g;
        ggml_tensor* norm1_b;
        ggml_tensor* norm2_g;
        ggml_tensor* norm2_b;
    };
    std::vector<layer> layers;
};

struct piper_sdp_convflow {
    ggml_tensor* pre_w;
    ggml_tensor* pre_b; // (channels, 1, 1)
    piper_dds_conv dds;
    ggml_tensor* proj_w;
    ggml_tensor* proj_b; // (3*bins-1, channels, 1)
};

struct piper_flow_block {
    ggml_tensor* pre_w;
    ggml_tensor* pre_b; // (hidden, half, 1)
    ggml_tensor* post_w;
    ggml_tensor* post_b; // (half, hidden, 1)
    // WaveNet layers
    struct wn_layer {
        ggml_tensor* in_w;
        ggml_tensor* in_b; // dilated conv
        ggml_tensor* res_w;
        ggml_tensor* res_b; // 1x1 res/skip
    };
    std::vector<wn_layer> wn;
    ggml_tensor *cond_w, *cond_b; // from the speaker, for all layers together; nullptr for single-speaker
};

// Steps with a residual each. Voices up to medium quality have two steps of one convolution (HiFi-GAN's ResBlock2),
// those of high quality three of two (ResBlock1).
struct piper_resblock {
    struct step {
        ggml_tensor *conv1_w, *conv1_b;
        ggml_tensor *conv2_w, *conv2_b; // null in ResBlock2
        int dilation;                   // of conv1; conv2 has none
    };
    std::vector<step> steps;
};

struct piper_weights {
    // Text encoder
    ggml_tensor* emb;    // (num_symbols, hidden)
    ggml_tensor* proj_w; // (2*inter, hidden, 1)
    ggml_tensor* proj_b;
    std::vector<piper_enc_layer> enc_layers;

    // Stochastic duration predictor
    ggml_tensor* dp_pre_w;
    ggml_tensor* dp_pre_b;
    ggml_tensor* dp_proj_w;
    ggml_tensor* dp_proj_b;
    piper_dds_conv dp_convs;
    ggml_tensor* dp_flow0_m;                  // ElementwiseAffine mean (2, 1)
    ggml_tensor* dp_flow0_logs;               // ElementwiseAffine log-scale (2, 1), may be null
    std::vector<piper_sdp_convflow> dp_flows; // ConvFlow layers

    // Residual coupling flow
    std::vector<piper_flow_block> flow_blocks;

    // HiFi-GAN decoder
    ggml_tensor* dec_conv_pre_w;
    ggml_tensor* dec_conv_pre_b;
    struct ups_stage {
        ggml_tensor* w;
        ggml_tensor* b;
        ggml_tensor* w_perm = nullptr;
    };
    std::vector<ups_stage> dec_ups;
    std::vector<piper_resblock> dec_resblocks;
    ggml_tensor* dec_conv_post_w;

    // Speaker embedding (multi-speaker models only)
    ggml_tensor* spk_emb; // (512, speakers), nullptr for single-speaker
    ggml_tensor *dp_cond_w, *dp_cond_b;
    ggml_tensor *dec_cond_w, *dec_cond_b;
};

// ── Context ────────────────────────────────────────────────────────

struct piper_tts_context {
    core_cpu_conv1d::PackedConvs convs;
    piper_hparams hp;
    piper_weights w;
    std::vector<phoneme_map_entry> pmap;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;

    // Weight storage
    ggml_context* w_ctx = nullptr;
    ggml_backend_buffer_t w_buf = nullptr;
    ggml_context* ctx_perm = nullptr;
    ggml_backend_buffer_t buf_perm = nullptr;

    // Runtime params (mutable)
    float noise_scale;
    float length_scale;
    float noise_w;
    int speaker_id;
    uint32_t seed; // 0 = non-deterministic (std::random_device)
    std::string espeak_voice;

    int verbosity;
    int n_threads;
    std::string dump_dir; // if non-empty, dump intermediates for diff harness

    // Pre-cached F32 weight data. Populated at init to avoid repeated
    // ggml_backend_tensor_get + dequant on every synthesis call.
    // Gated by CRISPASR_PIPER_WEIGHT_CACHE (default ON).
    std::unordered_map<ggml_tensor*, std::vector<float>> weight_cache;
    bool weight_cache_enabled = true;
};

// ── Diff harness: dump intermediate tensors to binary files ────────
static void dump_stage(const piper_tts_context* ctx, const char* label, const float* data, size_t n) {
    if (ctx->dump_dir.empty())
        return;
    std::string path = ctx->dump_dir + "/" + label + ".bin";
    FILE* f = fopen(path.c_str(), "wb");
    if (f) {
        fwrite(data, sizeof(float), n, f);
        fclose(f);
    }
}

static void dump_stage_i64(const piper_tts_context* ctx, const char* label, const int64_t* data, size_t n) {
    if (ctx->dump_dir.empty())
        return;
    std::string path = ctx->dump_dir + "/" + label + ".bin";
    FILE* f = fopen(path.c_str(), "wb");
    if (f) {
        fwrite(data, sizeof(int64_t), n, f);
        fclose(f);
    }
}

// ── Helper: tiny ggml graph compute ────────────────────────────────
// Build a small graph, allocate ephemeral buffers, compute, return.
// Used for each sub-module.
namespace {
struct mini_graph {
    ggml_context* ctx = nullptr;
    ggml_backend_sched_t sched = nullptr;

    mini_graph(ggml_backend_sched_t sched_, size_t ctx_size = 16 * 1024 * 1024) : sched(sched_) {
        struct ggml_init_params params = {
            ctx_size, nullptr, true /* no_alloc */
        };
        ctx = ggml_init(params);
    }
    ~mini_graph() {
        if (ctx)
            ggml_free(ctx);
    }

    // Build, reserve, compute, read output into a float vector.
    std::vector<float> compute(ggml_tensor* output, int /*n_threads*/) {
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 16384, false);
        ggml_build_forward_expand(gf, output);

        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            fprintf(stderr, "piper_tts: graph alloc failed\n");
            return {};
        }
        ggml_backend_sched_graph_compute(sched, gf);

        int n = (int)ggml_nelements(output);
        std::vector<float> result(n);
        ggml_backend_tensor_get(output, result.data(), 0, n * sizeof(float));
        return result;
    }

    // Compute and read into a pre-allocated buffer.
    bool compute_into(ggml_tensor* output, float* dst, size_t nbytes, int /*n_threads*/) {
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 16384, false);
        ggml_build_forward_expand(gf, output);

        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            fprintf(stderr, "piper_tts: graph alloc failed\n");
            return false;
        }
        ggml_backend_sched_graph_compute(sched, gf);
        ggml_backend_tensor_get(output, dst, 0, nbytes);
        return true;
    }

    // Set input data on a tensor (after alloc).
    void set_input(ggml_tensor* t, const void* data, size_t nbytes) { ggml_backend_tensor_set(t, data, 0, nbytes); }
};
} // namespace

// ── Tensor read helper (handles F16→F32 conversion) ───────────────
// When g_piper_ctx is set and its weight_cache contains t, the cached
// F32 data is returned directly (no backend round-trip or dequant).
// g_piper_ctx is set at the top of each synthesize call and cleared
// on return — safe because piper synthesis is single-threaded.

static piper_tts_context* g_piper_ctx = nullptr;

static void read_tensor_f32(ggml_tensor* t, std::vector<float>& out) {
    // Fast path: return pre-cached F32 data if available.
    if (g_piper_ctx && g_piper_ctx->weight_cache_enabled) {
        auto it = g_piper_ctx->weight_cache.find(t);
        if (it != g_piper_ctx->weight_cache.end()) {
            out = it->second;
            return;
        }
    }

    const int64_t n = ggml_nelements(t);
    out.resize(n);
    const size_t nbytes = ggml_nbytes(t);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, nbytes);
    } else {
        // F16 or quantized (Q4_K, Q8_0, etc.) — dequantize via type traits.
        std::vector<uint8_t> raw(nbytes);
        ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
        const auto to_float = ggml_get_type_traits(t->type)->to_float;
        if (to_float) {
            to_float(raw.data(), out.data(), n);
        } else {
            fprintf(stderr, "piper_tts: unsupported tensor type %d for '%s'\n", (int)t->type, t->name);
            std::fill(out.begin(), out.end(), 0.0f);
        }
    }
}

// ── Layer norm ─────────────────────────────────────────────────────
// VITS uses channels-first layout (C, T). LayerNorm is over the C dim.
// ggml_norm works on dim 0, which IS the C dim in our (C, T) layout.

static ggml_tensor* layer_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* gamma, ggml_tensor* beta) {
    x = ggml_norm(ctx, x, 1e-5f);
    x = ggml_mul(ctx, x, gamma);
    x = ggml_add(ctx, x, beta);
    return x;
}

// ── Conv1d helper (channels-first) ─────────────────────────────────
// Input:  x (C_in, T), w (K, C_in, C_out) [ggml layout], b (C_out,)
// Output: (C_out, T_out) where T_out depends on padding.

// ── CPU attention with windowed relative position bias ─────────────
// VITS uses relative position embeddings (window_size=4 → 9 positions).
// All data layout: [t * C + c] for (C, T) tensors (channel-major per timestep).

static void cpu_multihead_attention_relpos(const std::vector<float>& x, // (C, T) input
                                           const piper_enc_layer& layer, int C, int T, int H, int D,
                                           int W, // W = window_size
                                           std::vector<float>& out,
                                           int n_threads) // (C, T) output (attention result before output proj)
{
    // 1. Linear projections via 1x1 conv weights
    std::vector<float> wq, bq, wk, bk, wv, bv;
    read_tensor_f32(layer.conv_q_w, wq);
    read_tensor_f32(layer.conv_q_b, bq);
    read_tensor_f32(layer.conv_k_w, wk);
    read_tensor_f32(layer.conv_k_b, bk);
    read_tensor_f32(layer.conv_v_w, wv);
    read_tensor_f32(layer.conv_v_b, bv);

    // Q, K, V: (C, T) via 1x1 conv. ne=[1,C,C] → flat[ci + co*C]
    std::vector<float> Q(C * T), K(C * T), V(C * T);
    if (!piper_use_scalar()) {
        // Q/K/V[T,C] = x[T,C] @ w^T[C,C] + bias[C]
        // Weight layout: w[ci + co*C] = column-major; CblasTrans reads as [C_in × C_out].
        core_cpu_gemm::run(false, true, T, C, C, 1.0f, x.data(), C, wq.data(), C, Q.data(), C, n_threads);
        core_cpu_gemm::run(false, true, T, C, C, 1.0f, x.data(), C, wk.data(), C, K.data(), C, n_threads);
        core_cpu_gemm::run(false, true, T, C, C, 1.0f, x.data(), C, wv.data(), C, V.data(), C, n_threads);
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < C; c++) {
                Q[t * C + c] += bq[c];
                K[t * C + c] += bk[c];
                V[t * C + c] += bv[c];
            }
        }
    } else {
        for (int t = 0; t < T; t++) {
            for (int co = 0; co < C; co++) {
                float sq = bq[co], sk = bk[co], sv = bv[co];
                for (int ci = 0; ci < C; ci++) {
                    float xv = x[t * C + ci];
                    sq += xv * wq[ci + co * C];
                    sk += xv * wk[ci + co * C];
                    sv += xv * wv[ci + co * C];
                }
                Q[t * C + co] = sq;
                K[t * C + co] = sk;
                V[t * C + co] = sv;
            }
        }
    }

    // 2. Load relative position embeddings
    // emb_rel_k: ggml ne=(D, 2W+1, 1) → flat[d + r*D], r ∈ [0, 2W]
    // emb_rel_v: same shape
    int n_rel = 2 * W + 1;
    std::vector<float> rel_k, rel_v;
    read_tensor_f32(layer.emb_rel_k, rel_k);
    read_tensor_f32(layer.emb_rel_v, rel_v);

    float inv_sqrt_d = 1.0f / sqrtf((float)D);

    // 3. Compute attention per head
    // Q,K,V are (C,T) = (H*D, T). Head h uses channels [h*D, (h+1)*D).
    out.resize(C * T, 0.0f);

    for (int h = 0; h < H; h++) {
        int ch_off = h * D;

        // 3a. Attention scores: Q_h@K_h^T / sqrt(D) + relative key bias
        std::vector<float> scores(T * T);
        if (!piper_use_scalar()) {
            core_cpu_gemm::run(false, true, T, T, D, inv_sqrt_d, Q.data() + ch_off, C, K.data() + ch_off, C,
                               scores.data(), T, n_threads);
        } else {
            for (int i = 0; i < T; i++) {
                for (int j = 0; j < T; j++) {
                    float s = 0;
                    for (int d = 0; d < D; d++)
                        s += Q[i * C + ch_off + d] * K[j * C + ch_off + d];
                    scores[i * T + j] = s * inv_sqrt_d;
                }
            }
        }

        // Relative key bias — 2W+1 window only, O(T*2W*D) << O(T²*D)
        for (int i = 0; i < T; i++) {
            int j0 = std::max(0, i - W), j1 = std::min(T, i + W + 1);
            for (int j = j0; j < j1; j++) {
                int r = j - i + W;
                float rel_s = 0;
                for (int d = 0; d < D; d++)
                    rel_s += Q[i * C + ch_off + d] * rel_k[d + r * D];
                scores[i * T + j] += rel_s * inv_sqrt_d;
            }
        }

        // 3b. Softmax over j dimension
        for (int i = 0; i < T; i++) {
            float max_s = scores[i * T];
            for (int j = 1; j < T; j++) {
                if (scores[i * T + j] > max_s)
                    max_s = scores[i * T + j];
            }
            float sum_e = 0;
            for (int j = 0; j < T; j++) {
                scores[i * T + j] = expf(scores[i * T + j] - max_s);
                sum_e += scores[i * T + j];
            }
            for (int j = 0; j < T; j++)
                scores[i * T + j] /= sum_e;
        }

        // 3c. V accumulation + relative value bias
        if (!piper_use_scalar()) {
            std::vector<float> tmp(T * D, 0.0f);
            core_cpu_gemm::run(false, false, T, D, T, 1.0f, scores.data(), T, V.data() + ch_off, C, tmp.data(), D,
                               n_threads);
            for (int i = 0; i < T; i++) {
                int j0 = std::max(0, i - W), j1 = std::min(T, i + W + 1);
                for (int j = j0; j < j1; j++) {
                    int r = j - i + W;
                    float w_ij = scores[i * T + j];
                    for (int d = 0; d < D; d++)
                        tmp[i * D + d] += w_ij * rel_v[d + r * D];
                }
            }
            for (int t = 0; t < T; t++)
                std::memcpy(out.data() + t * C + ch_off, tmp.data() + t * D, D * sizeof(float));
        } else {
            for (int i = 0; i < T; i++) {
                for (int d = 0; d < D; d++) {
                    float s = 0;
                    for (int j = 0; j < T; j++) {
                        float w_ij = scores[i * T + j];
                        s += w_ij * V[j * C + ch_off + d];
                        int r = j - i + W;
                        if (r >= 0 && r < n_rel)
                            s += w_ij * rel_v[d + r * D];
                    }
                    out[i * C + ch_off + d] = s;
                }
            }
        }
    }
}

// ── CPU 1x1 conv ──────────────────────────────────────────────────
static void cpu_conv1x1(const std::vector<float>& x, // (C_in, T)
                        ggml_tensor* w_t, ggml_tensor* b_t, int C_in, int C_out, int T,
                        std::vector<float>& out) // (C_out, T)
{
    std::vector<float> w, b;
    read_tensor_f32(w_t, w);
    read_tensor_f32(b_t, b);
    out.resize(C_out * T);
    for (int t = 0; t < T; t++) {
        for (int co = 0; co < C_out; co++) {
            float s = b[co];
            for (int ci = 0; ci < C_in; ci++) {
                s += x[t * C_in + ci] * w[ci + co * C_in];
            }
            out[t * C_out + co] = s;
        }
    }
}

// ── CPU layer norm (over channel dim) ─────────────────────────────
static void cpu_layer_norm(std::vector<float>& x, // (C, T) — modified in place
                           ggml_tensor* g_t, ggml_tensor* b_t, int C, int T) {
    std::vector<float> g, b;
    read_tensor_f32(g_t, g);
    read_tensor_f32(b_t, b);
    for (int t = 0; t < T; t++) {
        float mean = 0, var = 0;
        for (int c = 0; c < C; c++)
            mean += x[t * C + c];
        mean /= C;
        for (int c = 0; c < C; c++) {
            float d = x[t * C + c] - mean;
            var += d * d;
        }
        var /= C;
        float inv_std = 1.0f / sqrtf(var + 1e-5f);
        for (int c = 0; c < C; c++) {
            x[t * C + c] = (x[t * C + c] - mean) * inv_std * g[c] + b[c];
        }
    }
}

// ── Text Encoder forward ───────────────────────────────────────────
// Implements the VITS TextEncoder with relative position attention.
// Attention is computed on CPU for the relative position bias.
// FFN and projection use ggml graphs.

static void text_encoder_forward(piper_tts_context* ctx, const std::vector<int64_t>& phoneme_ids,
                                 std::vector<float>& out_enc,    // (hidden_channels, T) raw encoder output for SDP
                                 std::vector<float>& out_mean,   // (inter_channels, T)
                                 std::vector<float>& out_logvar) // (inter_channels, T)
{
    const auto& hp = ctx->hp;
    const auto& w = ctx->w;
    const int T = (int)phoneme_ids.size();
    const int C = (int)hp.hidden_channels;
    const int half = (int)hp.inter_channels;
    const int H = (int)hp.n_heads;
    const int D = (int)hp.head_dim;
    const int W = 4; // VITS window_size for relative attention

    if (ctx->verbosity >= 2) {
        fprintf(stderr, "piper_tts: text_encoder_forward T=%d C=%d\n", T, C);
    }

    // ── Embedding lookup ──
    float sqrt_c = sqrtf((float)C);
    int emb_ne0 = (int)ctx->w.emb->ne[0]; // C
    int emb_ne1 = (int)ctx->w.emb->ne[1]; // n_vocab
    // Quantized-safe read: the old else-branch memcpy'd n*sizeof(float) bytes,
    // which over-reads + garbles a quantized emb (piper ships it F16 today).
    std::vector<float> emb_table = core_cpu::to_f32(ctx->w.emb);

    std::vector<float> x(C * T);
    for (int t = 0; t < T; t++) {
        int id = (int)phoneme_ids[t];
        if (id < 0 || id >= emb_ne1)
            id = 0;
        for (int c = 0; c < C; c++) {
            x[t * C + c] = emb_table[id * emb_ne0 + c] * sqrt_c;
        }
    }

    // ── Encoder layers (attention on CPU, FFN via ggml) ──
    for (uint32_t il = 0; il < hp.n_layers_enc; il++) {
        const auto& layer = w.enc_layers[il];

        // Attention with relative position bias (CPU)
        std::vector<float> attn_out;
        cpu_multihead_attention_relpos(x, layer, C, T, H, D, W, attn_out, ctx->n_threads);

        // Output projection (1x1 conv)
        std::vector<float> o;
        cpu_conv1x1(attn_out, layer.conv_o_w, layer.conv_o_b, C, C, T, o);

        // Post-norm: x = norm1(x + o)
        for (int i = 0; i < C * T; i++)
            x[i] += o[i];
        cpu_layer_norm(x, layer.norm1_g, layer.norm1_b, C, T);

        {
            char label[64];
            snprintf(label, sizeof(label), "enc_layer%u_post_attn", il);
            dump_stage(ctx, label, x.data(), x.size());
        }

        // FFN via ggml graph (conv k=3 pad=1 → ReLU → conv k=3 pad=1)
        {
            mini_graph mg(ctx->sched, 4 * 1024 * 1024);
            auto* gc = mg.ctx;

            ggml_tensor* x_in = ggml_new_tensor_2d(gc, GGML_TYPE_F32, C, T);
            ggml_set_name(x_in, "ffn_in");
            ggml_set_input(x_in);

            ggml_tensor* ff = ctx->convs.conv1d(gc, x_in, layer.ffn_c1_w, layer.ffn_c1_b, 1, 1);
            ff = ggml_relu(gc, ff);
            ff = ctx->convs.conv1d(gc, ff, layer.ffn_c2_w, layer.ffn_c2_b, 1, 1);

            ggml_cgraph* gf = ggml_new_graph_custom(gc, 1024, false);
            ggml_build_forward_expand(gf, ff);
            ggml_backend_sched_reset(mg.sched);
            if (!ggml_backend_sched_alloc_graph(mg.sched, gf)) {
                fprintf(stderr, "piper_tts: FFN graph alloc failed\n");
                return;
            }
            ggml_backend_tensor_set(x_in, x.data(), 0, C * T * sizeof(float));
            ggml_backend_sched_graph_compute(mg.sched, gf);

            std::vector<float> ff_out(C * T);
            ggml_backend_tensor_get(ff, ff_out.data(), 0, C * T * sizeof(float));

            // Post-norm: x = norm2(x + ff_out)
            for (int i = 0; i < C * T; i++)
                x[i] += ff_out[i];
            cpu_layer_norm(x, layer.norm2_g, layer.norm2_b, C, T);

            {
                char label[64];
                snprintf(label, sizeof(label), "enc_layer%u_post_ffn", il);
                dump_stage(ctx, label, x.data(), x.size());
            }
        }
    }

    // Save raw encoder output for SDP
    out_enc = x;
    dump_stage(ctx, "enc_output", x.data(), x.size());

    // ── Final projection for mean/logvar via ggml ──
    {
        mini_graph mg(ctx->sched, 4 * 1024 * 1024);
        auto* gc = mg.ctx;

        ggml_tensor* x_in = ggml_new_tensor_2d(gc, GGML_TYPE_F32, C, T);
        ggml_set_name(x_in, "proj_in");
        ggml_set_input(x_in);

        ggml_tensor* proj = ctx->convs.conv1d(gc, x_in, w.proj_w, w.proj_b);

        ggml_cgraph* gf = ggml_new_graph_custom(gc, 256, false);
        ggml_build_forward_expand(gf, proj);
        ggml_backend_sched_reset(mg.sched);
        if (!ggml_backend_sched_alloc_graph(mg.sched, gf)) {
            fprintf(stderr, "piper_tts: proj graph alloc failed\n");
            return;
        }
        ggml_backend_tensor_set(x_in, x.data(), 0, C * T * sizeof(float));
        ggml_backend_sched_graph_compute(mg.sched, gf);

        int proj_size = 2 * half * T;
        std::vector<float> proj_data(proj_size);
        ggml_backend_tensor_get(proj, proj_data.data(), 0, proj_size * sizeof(float));
        dump_stage(ctx, "enc_proj", proj_data.data(), proj_size);

        out_mean.resize(half * T);
        out_logvar.resize(half * T);
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < half; c++) {
                out_mean[c + t * half] = proj_data[c + t * 2 * half];
                out_logvar[c + t * half] = proj_data[c + half + t * 2 * half];
            }
        }
    }
}

// ── Stochastic Duration Predictor ──────────────────────────────────
// Forward (reverse=true for inference): noise → SDP flows → log-durations
// This is the most complex module due to the rational quadratic spline
// transforms in the ConvFlow layers.

// DDSConv forward: n_layers of depthwise separable conv + norms
static void dds_conv_forward(piper_tts_context* /*pctx*/, const piper_dds_conv& dds,
                             const std::vector<float>& x_in, // (C, T)
                             int C, int T,
                             std::vector<float>& out) // (C, T)
{
    // Each DDSConv layer:
    //   x → depthwise conv (k=3, pad=dilation, dilation=2^layer) → norm1
    //   → 1x1 conv → norm2 → ReLU → residual add
    // We compute this on CPU without ggml for simplicity (small tensors).

    out = x_in; // start with residual

    for (size_t il = 0; il < dds.layers.size(); il++) {
        const auto& layer = dds.layers[il];
        int K = 3;
        // VITS DDSConv: dilation = kernel_size^i (k=3 → 1, 3, 9, 27, ...)
        int dilation = 1;
        for (size_t p = 0; p < il; p++)
            dilation *= K;
        int pad = dilation; // (K-1)*dilation/2 = dilation for K=3
        std::vector<float> w_sep, b_sep;
        read_tensor_f32(layer.conv_sep_w, w_sep);
        read_tensor_f32(layer.conv_sep_b, b_sep);

        // Depthwise conv: for each channel independently
        std::vector<float> padded(C * (T + 2 * pad), 0.0f);
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < C; c++) {
                padded[(t + pad) * C + c] = out[t * C + c];
            }
        }

        std::vector<float> dw_out(C * T, 0.0f);
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < C; c++) {
                float sum = b_sep[c];
                for (int k = 0; k < K; k++) {
                    int ti = t + k * dilation;
                    // ggml ne=[K,1,C]: flat[k + c*K]
                    sum += padded[ti * C + c] * w_sep[k + c * K];
                }
                dw_out[t * C + c] = sum;
            }
        }

        // Layer norm 1
        std::vector<float> n1g, n1b;
        read_tensor_f32(layer.norm1_g, n1g);
        read_tensor_f32(layer.norm1_b, n1b);
        for (int t = 0; t < T; t++) {
            float mean = 0, var = 0;
            for (int c = 0; c < C; c++)
                mean += dw_out[t * C + c];
            mean /= C;
            for (int c = 0; c < C; c++) {
                float d = dw_out[t * C + c] - mean;
                var += d * d;
            }
            var /= C;
            for (int c = 0; c < C; c++) {
                dw_out[t * C + c] = (dw_out[t * C + c] - mean) / sqrtf(var + 1e-5f) * n1g[c] + n1b[c];
            }
        }

        // GELU after norm1 (VITS DDSConv applies GELU after both norms)
        for (int i = 0; i < C * T; i++) {
            float v = dw_out[i];
            dw_out[i] = v * 0.5f * (1.0f + erff(v * 0.7071067811865476f));
        }

        // 1x1 conv (linear)
        std::vector<float> w_1x1, b_1x1;
        read_tensor_f32(layer.conv_1x1_w, w_1x1);
        read_tensor_f32(layer.conv_1x1_b, b_1x1);

        std::vector<float> lin_out(C * T, 0.0f);
        // w_1x1 is (1, C_in, C_out) in ggml → (C_out, C_in) matmul
        for (int t = 0; t < T; t++) {
            for (int co = 0; co < C; co++) {
                float sum = b_1x1[co];
                for (int ci = 0; ci < C; ci++) {
                    // ggml 1x1 conv weight ne=[1,Cin,Cout]: flat[ci + co*Cin]
                    sum += dw_out[t * C + ci] * w_1x1[ci + co * C];
                }
                lin_out[t * C + co] = sum;
            }
        }

        // Layer norm 2
        std::vector<float> n2g, n2b;
        read_tensor_f32(layer.norm2_g, n2g);
        read_tensor_f32(layer.norm2_b, n2b);
        for (int t = 0; t < T; t++) {
            float mean = 0, var = 0;
            for (int c = 0; c < C; c++)
                mean += lin_out[t * C + c];
            mean /= C;
            for (int c = 0; c < C; c++) {
                float d = lin_out[t * C + c] - mean;
                var += d * d;
            }
            var /= C;
            for (int c = 0; c < C; c++) {
                lin_out[t * C + c] = (lin_out[t * C + c] - mean) / sqrtf(var + 1e-5f) * n2g[c] + n2b[c];
            }
        }

        // GELU + residual (VITS DDSConv uses GELU activation)
        for (int i = 0; i < C * T; i++) {
            float v = lin_out[i];
            // GELU approximation: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            float g = v * 0.5f * (1.0f + erff(v * 0.7071067811865476f));
            out[i] += g;
        }
    }
}

// SDP ConvFlow inverse: z → conditioning → spline inverse → z_updated
static void sdp_convflow_inverse(piper_tts_context* pctx, const piper_sdp_convflow& cf,
                                 std::vector<float>& z,       // (2, T) — modified in place
                                 const std::vector<float>& h, // (C, T) conditioning from encoder
                                 int C, int T, int num_bins) {
    // ConvFlow with coupling:
    // Split z into z0 (channel 0) and z1 (channel 1)
    // z0 is unchanged, z1 is transformed conditioned on z0
    // In reverse: z1 = spline_inverse(z1, params_from(z0, h))

    // 1. Project z0 to hidden dim
    std::vector<float> z0(T);
    for (int t = 0; t < T; t++)
        z0[t] = z[t * 2 + 0];

    // pre conv (1→C)
    std::vector<float> w_pre, b_pre;
    read_tensor_f32(cf.pre_w, w_pre);
    read_tensor_f32(cf.pre_b, b_pre);

    std::vector<float> h_cond(C * T);
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < C; c++) {
            h_cond[t * C + c] = z0[t] * w_pre[c] + b_pre[c] + h[t * C + c];
        }
    }

    // 2. DDSConv conditioning
    std::vector<float> h_out;
    dds_conv_forward(pctx, cf.dds, h_cond, C, T, h_out);

    // 3. Project to spline params: (C, T) → (3*bins-1, T)
    int n_params = 3 * num_bins - 1;
    std::vector<float> w_proj, b_proj;
    read_tensor_f32(cf.proj_w, w_proj);
    read_tensor_f32(cf.proj_b, b_proj);

    std::vector<float> params(n_params * T);
    for (int t = 0; t < T; t++) {
        for (int p = 0; p < n_params; p++) {
            float sum = b_proj[p];
            for (int c = 0; c < C; c++) {
                // ggml ne=[1,C,n_params]: flat[c + p*C]
                sum += h_out[t * C + c] * w_proj[c + p * C];
            }
            params[t * n_params + p] = sum;
        }
    }

    // 4. Scale widths and heights by 1/sqrt(filter_channels) (VITS ConvFlow)
    float inv_sqrt_fc = 1.0f / sqrtf((float)C);
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < 2 * num_bins; i++) { // first 2*num_bins = widths + heights
            params[t * n_params + i] *= inv_sqrt_fc;
        }
        // derivatives (last num_bins-1 values) are NOT scaled
    }

    // 5. Apply spline inverse to z1
    float range_min = -5.0f, range_max = 5.0f;
    for (int t = 0; t < T; t++) {
        float z1 = z[t * 2 + 1];

        // Identity pass-through for values outside spline range
        if (z1 <= range_min || z1 >= range_max) {
            continue; // identity tail
        }

        const float* p = &params[t * n_params];
        const float* w_bins = p;
        const float* h_bins = p + num_bins;
        const float* d_knots = p + 2 * num_bins;
        z[t * 2 + 1] = core_rq_spline::inverse(z1, w_bins, h_bins, d_knots, num_bins, range_min, range_max);
    }
}

// What a speaker adds to every frame somewhere: weight * embedding + bias, or nothing in models with one speaker.
static std::vector<float> speaker_cond(piper_tts_context* ctx, ggml_tensor* weight, ggml_tensor* bias) {
    std::vector<float> out;
    if (!weight)
        return out;
    std::vector<float> emb, wt;
    read_tensor_f32(ctx->w.spk_emb, emb);
    read_tensor_f32(weight, wt);
    read_tensor_f32(bias, out);
    const size_t n = (size_t)ctx->w.spk_emb->ne[0];
    const float* g = emb.data() + n * (size_t)ctx->speaker_id;
    for (size_t c = 0; c < out.size(); c++) {
        for (size_t i = 0; i < n; i++)
            out[c] += wt[c * n + i] * g[i];
    }
    return out;
}

static void sdp_forward(piper_tts_context* ctx,
                        const std::vector<float>& h_enc, // (hidden, T) encoder output
                        int T, float noise_w,
                        std::vector<float>& log_durations) // (T,) output
{
    const auto& hp = ctx->hp;
    const auto& w = ctx->w;
    int C = (int)hp.hidden_channels;
    int num_bins = (int)hp.sdp_num_bins;

    // VITS SDP: x = dp.proj(dp.convs(dp.pre(detach(h_enc))))
    // Read pre weights
    std::vector<float> w_pre2, b_pre2;
    read_tensor_f32(w.dp_pre_w, w_pre2);
    read_tensor_f32(w.dp_pre_b, b_pre2);

    // 1x1 conv: dp.pre on h_enc → h
    std::vector<float> h((size_t)C * T);
    core_cpu_conv1d::conv1d_same(h_enc.data(), h.data(), T, w_pre2.data(), b_pre2.data(), 1, C, C, 1, ctx->n_threads);
    dump_stage(ctx, "sdp_pre", h.data(), h.size());
    const std::vector<float> speaker = speaker_cond(ctx, w.dp_cond_w, w.dp_cond_b);
    if (!speaker.empty()) {
        for (int t = 0; t < T; t++)
            for (int c = 0; c < C; c++)
                h[(size_t)t * C + c] += speaker[c];
    }

    // 2. DDSConv conditioning
    std::vector<float> h_dds;
    dds_conv_forward(ctx, w.dp_convs, h, C, T, h_dds);
    dump_stage(ctx, "sdp_ddsconv", h_dds.data(), h_dds.size());

    // 3. dp.proj after DDSConv (VITS: x = self.proj(self.convs(self.pre(x))))
    std::vector<float> w_proj2, b_proj2;
    read_tensor_f32(w.dp_proj_w, w_proj2);
    read_tensor_f32(w.dp_proj_b, b_proj2);

    std::vector<float> h_cond((size_t)C * T);
    core_cpu_conv1d::conv1d_same(h_dds.data(), h_cond.data(), T, w_proj2.data(), b_proj2.data(), 1, C, C, 1,
                                 ctx->n_threads);
    dump_stage(ctx, "sdp_proj", h_cond.data(), h_cond.size());

    if (ctx->verbosity >= 2) {
        float h_sum = 0, h_max = 0;
        for (size_t i = 0; i < h_cond.size(); i++) {
            h_sum += h_cond[i];
            if (fabsf(h_cond[i]) > h_max)
                h_max = fabsf(h_cond[i]);
        }
        fprintf(stderr, "piper_tts: SDP conditioning mean=%.4f max_abs=%.4f\n", h_sum / (float)h_cond.size(), h_max);
    }

    // 3. Generate noise z ~ N(0, noise_w²)
    std::vector<float> z(2 * T, 0.0f);
    if (noise_w > 0) {
        // Seeded when ctx->seed is set, so synthesis is reproducible; otherwise
        // std::random_device as before. +1/+2 keep the two stochastic stages on
        // separate streams (same convention as melotts).
        std::mt19937 gen(ctx->seed ? ctx->seed + 1 : (uint32_t)std::random_device()());
        std::normal_distribution<float> dist(0.0f, noise_w);
        for (int i = 0; i < 2 * T; i++) {
            z[i] = dist(gen);
        }
    }

    // 4. Run SDP flows in reverse mode.
    // Original flow list: [ElemAffine(0), Flip(1), Flip(2), ConvFlow(3), Flip(4), ConvFlow(5), Flip(6), ConvFlow(7)]
    // VITS reverse: reversed(flows)[:-2] = [ConvFlow(7), Flip(6), ConvFlow(5), Flip(4), ConvFlow(3), Flip(2)]
    // So we skip ElemAffine(0) and Flip(1) entirely.
    // Sequence: ConvFlow_7 → Flip → ConvFlow_5 → Flip → ConvFlow_3 → Flip

    int sdp_flow_onnx_ids[] = {7, 5, 3}; // ONNX flow indices for labeling
    for (int fi = (int)w.dp_flows.size() - 1; fi >= 0; fi--) {
        sdp_convflow_inverse(ctx, w.dp_flows[fi], z, h_cond, C, T, num_bins);

        // Dump z after this ConvFlow (before flip)
        {
            char label[64];
            snprintf(label, sizeof(label), "sdp_flow%d_z", sdp_flow_onnx_ids[w.dp_flows.size() - 1 - fi]);
            dump_stage(ctx, label, z.data(), z.size());
        }

        // Flip after each ConvFlow
        for (int t = 0; t < T; t++) {
            std::swap(z[t * 2 + 0], z[t * 2 + 1]);
        }
    }
    // ElementwiseAffine (flows.0) inverse: z = (z - m) * exp(-logs)
    // Piper includes this in the ONNX model (unlike standard VITS which skips it).
    if (w.dp_flow0_m) {
        std::vector<float> ea_m, ea_logs;
        read_tensor_f32(w.dp_flow0_m, ea_m);

        if (w.dp_flow0_logs) {
            read_tensor_f32(w.dp_flow0_logs, ea_logs);
        }

        for (int t = 0; t < T; t++) {
            for (int c = 0; c < 2; c++) {
                float m_val = (c < (int)ea_m.size()) ? ea_m[c] : 0.0f;
                float neg_logs = (w.dp_flow0_logs && c < (int)ea_logs.size()) ? -ea_logs[c] : 0.0f;
                z[t * 2 + c] = (z[t * 2 + c] - m_val) * expf(neg_logs);
            }
        }
    }

    // Dump the final logw (both channels, for comparison with ONNX which has (2,T))
    dump_stage(ctx, "sdp_logw", z.data(), z.size());

    // 5. Extract log-durations from z (take first channel)
    log_durations.resize(T);
    for (int t = 0; t < T; t++) {
        log_durations[t] = z[t * 2 + 0];
    }

    // Debug: print first few log-durations
    if (ctx->verbosity >= 2) {
        fprintf(stderr, "piper_tts: SDP log_dur[0:5] =");
        for (int t = 0; t < std::min(T, 5); t++) {
            fprintf(stderr, " %.4f", log_durations[t]);
        }
        fprintf(stderr, "\n");
    }
}

// ── Duration alignment ─────────────────────────────────────────────
// Expand encoder outputs from (C, T_text) to (C, T_audio) using
// duration-based alignment. Each phoneme position t is repeated
// duration[t] times.

static void duration_align(const std::vector<float>& enc_out, // (C, T_text) mean or logvar
                           const std::vector<int>& durations, // (T_text,) integer durations
                           int C, int T_text,
                           std::vector<float>& out) // (C, T_audio)
{
    int T_audio = 0;
    for (int d : durations)
        T_audio += d;

    out.resize(C * T_audio);
    int pos = 0;
    for (int t = 0; t < T_text; t++) {
        for (int d = 0; d < durations[t]; d++) {
            for (int c = 0; c < C; c++) {
                out[pos * C + c] = enc_out[t * C + c];
            }
            pos++;
        }
    }
}

// ── WaveNet forward (in coupling flow) ─────────────────────────────
// WaveNet conditioning network used in ResidualCouplingBlock.
// Input: x (half, T); the speaker is added before the gates.
// Output: (half, T) — mean and log_std of the affine transform.

static void wavenet_forward(piper_tts_context* pctx, const piper_flow_block& fb,
                            const std::vector<float>& x_in, // (hidden, T) after pre conv
                            int hidden, int T,
                            std::vector<float>& out) // (hidden, T)
{
    // WaveNet: n_layers of dilated gated conv + residual + skip connections
    // in_layer: dilated conv (hidden → 2*hidden, k=5, d=2^i)
    // split into two halves: tanh(a) * sigmoid(b)
    // res_skip_layer: 1x1 conv (hidden → 2*hidden or hidden)
    // split into residual and skip parts (or just skip for last layer)

    int n_layers = (int)fb.wn.size();
    std::vector<float> x = x_in;
    std::vector<float> skip_sum(hidden * T, 0.0f);
    const std::vector<float> speaker = speaker_cond(pctx, fb.cond_w, fb.cond_b); // (n_layers * 2 * hidden)

    for (int il = 0; il < n_layers; il++) {
        const auto& wn = fb.wn[il];
        int K = (int)pctx->hp.wn_kernel_size; // 5
        int dilation = 1;                     // VITS flow uses dilation_rate=1

        // Read in_layer weights
        int in_ch = hidden, out_ch = 2 * hidden;
        std::vector<float> w_in, b_in;
        read_tensor_f32(wn.in_w, w_in);
        read_tensor_f32(wn.in_b, b_in);

        // Dilated conv; ggml ne=[K,Cin,Cout]
        std::vector<float> conv_out((size_t)out_ch * T);
        core_cpu_conv1d::conv1d_same(x.data(), conv_out.data(), T, w_in.data(), b_in.data(), K, in_ch, out_ch, dilation,
                                     pctx->n_threads);
        if (!speaker.empty()) {
            const float* add = speaker.data() + (size_t)il * out_ch;
            for (int t = 0; t < T; t++)
                for (int c = 0; c < out_ch; c++)
                    conv_out[(size_t)t * out_ch + c] += add[c];
        }

        // Gated activation: tanh(first half) * sigmoid(second half)
        std::vector<float> gated(hidden * T);
        core_parallel::for_each_chunk_work(T, pctx->n_threads, (uint64_t)hidden * 16, 65536, [&](int t0, int t1) {
            for (int t = t0; t < t1; t++) {
                for (int c = 0; c < hidden; c++) {
                    float a = tanhf(conv_out[t * out_ch + c]);
                    float b = 1.0f / (1.0f + expf(-conv_out[t * out_ch + hidden + c]));
                    gated[t * hidden + c] = a * b;
                }
            }
        });

        // Res+skip layer: 1x1 conv
        int res_skip_out_ch = (int)wn.res_b->ne[0]; // bias = output channels

        std::vector<float> w_rs, b_rs;
        read_tensor_f32(wn.res_w, w_rs);
        read_tensor_f32(wn.res_b, b_rs);

        std::vector<float> rs_out_data((size_t)res_skip_out_ch * T);
        core_cpu_conv1d::conv1d_same(gated.data(), rs_out_data.data(), T, w_rs.data(), b_rs.data(), 1, hidden,
                                     res_skip_out_ch, 1, pctx->n_threads);

        if (il < n_layers - 1) {
            // Non-last layer: split into residual (hidden) + skip (hidden)
            for (int t = 0; t < T; t++) {
                for (int c = 0; c < hidden; c++) {
                    x[t * hidden + c] = x[t * hidden + c] + rs_out_data[t * res_skip_out_ch + c];
                    skip_sum[t * hidden + c] += rs_out_data[t * res_skip_out_ch + hidden + c];
                }
            }
        } else {
            // Last layer: all goes to skip
            for (int t = 0; t < T; t++) {
                for (int c = 0; c < hidden; c++) {
                    skip_sum[t * hidden + c] += rs_out_data[t * res_skip_out_ch + c];
                }
            }
        }
    }

    out = skip_sum;
}

// ── Residual Coupling Flow (inverse) ───────────────────────────────
// z → split into z0, z1 → WaveNet(z0) → affine inverse on z1 → concat

static void flow_inverse(piper_tts_context* pctx,
                         std::vector<float>& z, // (inter_channels, T) — modified in place
                         int T) {
    const auto& hp = pctx->hp;
    int C = (int)hp.inter_channels;
    int half = C / 2;

    // Process flow blocks in reverse order (inverse)
    for (int fi = (int)pctx->w.flow_blocks.size() - 1; fi >= 0; fi--) {
        const auto& fb = pctx->w.flow_blocks[fi];

        // Flip channels: VITS Flip = torch.flip(x, [1]) = reverse ALL channels
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < C / 2; c++) {
                std::swap(z[t * C + c], z[t * C + C - 1 - c]);
            }
        }

        // Split: z0 = z[:half], z1 = z[half:]
        std::vector<float> z0(half * T), z1(half * T);
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < half; c++) {
                z0[t * half + c] = z[t * C + c];
                z1[t * half + c] = z[t * C + half + c];
            }
        }

        // Pre conv: (half → hidden, 1x1)
        int hidden = C; // WaveNet hidden channels = inter_channels
        std::vector<float> w_pre, b_pre;
        read_tensor_f32(fb.pre_w, w_pre);
        read_tensor_f32(fb.pre_b, b_pre);

        std::vector<float> h((size_t)hidden * T);
        core_cpu_conv1d::conv1d_same(z0.data(), h.data(), T, w_pre.data(), b_pre.data(), 1, half, hidden, 1,
                                     pctx->n_threads);

        // Dump pre conv output
        {
            int flow_onnx_ids[] = {0, 2, 4, 6};
            char label[64];
            snprintf(label, sizeof(label), "flow%d_pre", flow_onnx_ids[fi]);
            dump_stage(pctx, label, h.data(), h.size());
        }

        // WaveNet
        std::vector<float> wn_out;
        wavenet_forward(pctx, fb, h, hidden, T, wn_out);

        // Dump WN output (skip_sum)
        {
            int flow_onnx_ids[] = {0, 2, 4, 6};
            char label[64];
            snprintf(label, sizeof(label), "flow%d_wn_out", flow_onnx_ids[fi]);
            dump_stage(pctx, label, wn_out.data(), wn_out.size());
        }

        // Post conv: (hidden → half, 1x1) → split into mean, log_std
        // Actually post projects hidden → half, and the output IS the mean.
        // The log_std is zero-initialized (VITS uses mean_only=True for coupling).
        // Wait, let me check: in VITS ResidualCouplingLayer, if mean_only:
        //   post = Conv1d(hidden, half, 1) → m = post(WN(z0))
        //   z1 = (z1 - m) in reverse mode
        // No log_std transform. Let me verify with the weight shapes.
        // post.weight is (half, hidden, 1) = 96 × 192 × 1 → checks out.
        // post.bias is (half,) = 96. Matches.

        std::vector<float> w_post, b_post;
        read_tensor_f32(fb.post_w, w_post);
        read_tensor_f32(fb.post_b, b_post);

        std::vector<float> m((size_t)half * T);
        core_cpu_conv1d::conv1d_same(wn_out.data(), m.data(), T, w_post.data(), b_post.data(), 1, hidden, half, 1,
                                     pctx->n_threads);

        // Dump flow block m
        {
            int flow_onnx_ids[] = {0, 2, 4, 6};
            char label[64];
            snprintf(label, sizeof(label), "flow%d_m", flow_onnx_ids[fi]);
            dump_stage(pctx, label, m.data(), m.size());
        }

        // Inverse affine (mean_only): z1 = z1 - m
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < half; c++) {
                z1[t * half + c] -= m[t * half + c];
            }
        }

        // Recombine
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < half; c++) {
                z[t * C + c] = z0[t * half + c];
                z[t * C + half + c] = z1[t * half + c];
            }
        }
    }
}

// ── HiFi-GAN Decoder ───────────────────────────────────────────────
// Uses ggml graph for the decoder since it's the largest compute.

static bool hifigan_decode(piper_tts_context* pctx,
                           const std::vector<float>& z, // (inter_channels, T_latent)
                           int T_latent, std::vector<float>& pcm_out) {
    const auto& hp = pctx->hp;
    const auto& w = pctx->w;
    int C_in = (int)hp.inter_channels;

    mini_graph mg(pctx->sched);
    auto* gc = mg.ctx;

    // Input tensor
    ggml_tensor* x_input = ggml_new_tensor_2d(gc, GGML_TYPE_F32, C_in, T_latent);
    ggml_set_name(x_input, "dec_input");
    ggml_set_input(x_input);

    // conv_pre: (inter → upsample_initial_channel, k=7, pad=3)
    ggml_tensor* x = pctx->convs.conv1d(gc, x_input, w.dec_conv_pre_w, w.dec_conv_pre_b, 3, 1);
    const std::vector<float> speaker = speaker_cond(pctx, w.dec_cond_w, w.dec_cond_b);
    ggml_tensor* speaker_input = nullptr;
    if (!speaker.empty()) {
        speaker_input = ggml_new_tensor_1d(gc, GGML_TYPE_F32, (int64_t)speaker.size()); // x is (channels, T)
        ggml_set_input(speaker_input);
        x = ggml_add(gc, x, speaker_input);
    }

    // Probe: conv_pre output
    ggml_tensor* probe_conv_pre = ggml_cont(gc, x);
    ggml_set_name(probe_conv_pre, "probe_conv_pre");

    // Upsample stages
    int n_resblocks_per_stage = (int)hp.resblock_kernels.size(); // 3
    int rb_idx = 0;

    for (uint32_t us = 0; us < hp.n_upsample_stages; us++) {
        // LeakyReLU(0.1)
        x = core_cpu_leaky_relu::leaky_relu(gc, x, 0.1f, pctx->convs.on_cpu);

        // ConvTranspose1d upsample
        int stride = (int)hp.upsample_rates[us];
        int kernel = (int)hp.upsample_kernels[us];
        int crop_each = (kernel - stride) / 2;

        if (pctx->convs.can_transpose(w.dec_ups[us].w, stride)) {
            x = pctx->convs.conv_transpose_1d(gc, x, w.dec_ups[us].w, w.dec_ups[us].b, stride, crop_each, crop_each);
        } else if (w.dec_ups[us].w_perm) {
            x = core_convt::convt1d_decomp(gc, x, w.dec_ups[us].w_perm, w.dec_ups[us].b, stride, kernel, crop_each,
                                           crop_each);
        } else {
            x = core_convt::convt1d_crop(gc, x, w.dec_ups[us].w, w.dec_ups[us].b, stride, crop_each, crop_each);
        }

        // MRF (Multi-Receptive-Field Fusion): average of resblocks
        ggml_tensor* sum_rb = nullptr;

        for (int ri = 0; ri < n_resblocks_per_stage; ri++) {
            const auto& rb = w.dec_resblocks[rb_idx + ri];
            int rk = (int)hp.resblock_kernels[ri];

            ggml_tensor* xr = x;
            for (const auto& st : rb.steps) {
                ggml_tensor* y = core_cpu_leaky_relu::leaky_relu(gc, xr, 0.1f, pctx->convs.on_cpu);
                y = pctx->convs.conv1d(gc, y, st.conv1_w, st.conv1_b, (rk - 1) * st.dilation / 2, st.dilation);
                if (st.conv2_w) {
                    y = core_cpu_leaky_relu::leaky_relu(gc, y, 0.1f, pctx->convs.on_cpu);
                    y = pctx->convs.conv1d(gc, y, st.conv2_w, st.conv2_b, (rk - 1) / 2, 1);
                }
                xr = ggml_add(gc, y, xr);
            }

            if (sum_rb == nullptr) {
                sum_rb = xr;
            } else {
                sum_rb = ggml_add(gc, sum_rb, xr);
            }
        }

        // Average
        x = ggml_scale(gc, sum_rb, 1.0f / (float)n_resblocks_per_stage);
        rb_idx += n_resblocks_per_stage;
    }

    // Probe: stage MRF outputs (use the last x as dec_stage2_mrf proxy)
    ggml_tensor* probe_mrf_last = ggml_cont(gc, x);
    ggml_set_name(probe_mrf_last, "probe_mrf_last");

    // Final: LeakyReLU → conv_post → tanh. This slope is 0.01 in piper's ONNX files, not 0.1.
    x = core_cpu_leaky_relu::leaky_relu(gc, x, 0.01f, pctx->convs.on_cpu);
    x = pctx->convs.conv1d(gc, x, w.dec_conv_post_w, nullptr, 3, 1);
    x = ggml_tanh(gc, x);

    // Build and compute
    ggml_cgraph* gf = ggml_new_graph_custom(gc, 16384, false);
    ggml_build_forward_expand(gf, x);
    ggml_build_forward_expand(gf, probe_conv_pre);
    ggml_build_forward_expand(gf, probe_mrf_last);

    ggml_backend_sched_reset(mg.sched);
    if (!ggml_backend_sched_alloc_graph(mg.sched, gf)) {
        fprintf(stderr, "piper_tts: HiFi-GAN graph alloc failed\n");
        return false;
    }

    // Set input
    ggml_backend_tensor_set(x_input, z.data(), 0, z.size() * sizeof(float));
    if (speaker_input)
        ggml_backend_tensor_set(speaker_input, speaker.data(), 0, speaker.size() * sizeof(float));

    core_sched_prof::compute(mg.sched, gf, "piper vocoder");

    // Dump decoder probes
    if (!pctx->dump_dir.empty()) {
        {
            int n = (int)ggml_nelements(probe_conv_pre);
            std::vector<float> tmp(n);
            ggml_backend_tensor_get(probe_conv_pre, tmp.data(), 0, n * sizeof(float));
            dump_stage(pctx, "dec_conv_pre", tmp.data(), n);
        }
        {
            int n = (int)ggml_nelements(probe_mrf_last);
            std::vector<float> tmp(n);
            ggml_backend_tensor_get(probe_mrf_last, tmp.data(), 0, n * sizeof(float));
            dump_stage(pctx, "dec_stage2_mrf", tmp.data(), n);
        }
    }

    // Read output
    int T_audio = (int)ggml_nelements(x);
    pcm_out.resize(T_audio);
    ggml_backend_tensor_get(x, pcm_out.data(), 0, T_audio * sizeof(float));
    return true;
}

// ── Weight loading ─────────────────────────────────────────────────

static thread_local int tl_missing_tensors = 0; // in the file that this thread loads

static ggml_tensor* require_tensor(const std::map<std::string, ggml_tensor*>& tensors, const std::string& name) {
    auto it = tensors.find(name);
    if (it == tensors.end()) {
        if (tl_missing_tensors++ < 5)
            fprintf(stderr, "piper_tts: missing tensor '%s'\n", name.c_str());
        return nullptr;
    }
    return it->second;
}

static ggml_tensor* try_tensor(const std::map<std::string, ggml_tensor*>& tensors, const std::string& name) {
    auto it = tensors.find(name);
    return (it != tensors.end()) ? it->second : nullptr;
}

static bool load_dds_conv(const std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix, int n_layers,
                          piper_dds_conv& dds) {
    dds.layers.resize(n_layers);
    for (int i = 0; i < n_layers; i++) {
        auto& l = dds.layers[i];
        std::string p = prefix + "." + std::to_string(i);
        l.conv_sep_w = require_tensor(tensors, prefix.substr(0, prefix.rfind('.')) + ".convs_sep." + std::to_string(i) +
                                                   ".weight");
        l.conv_sep_b =
            require_tensor(tensors, prefix.substr(0, prefix.rfind('.')) + ".convs_sep." + std::to_string(i) + ".bias");
        l.conv_1x1_w = require_tensor(tensors, prefix.substr(0, prefix.rfind('.')) + ".convs_1x1." + std::to_string(i) +
                                                   ".weight");
        l.conv_1x1_b =
            require_tensor(tensors, prefix.substr(0, prefix.rfind('.')) + ".convs_1x1." + std::to_string(i) + ".bias");
        l.norm1_g =
            require_tensor(tensors, prefix.substr(0, prefix.rfind('.')) + ".norms_1." + std::to_string(i) + ".gamma");
        l.norm1_b =
            require_tensor(tensors, prefix.substr(0, prefix.rfind('.')) + ".norms_1." + std::to_string(i) + ".beta");
        l.norm2_g =
            require_tensor(tensors, prefix.substr(0, prefix.rfind('.')) + ".norms_2." + std::to_string(i) + ".gamma");
        l.norm2_b =
            require_tensor(tensors, prefix.substr(0, prefix.rfind('.')) + ".norms_2." + std::to_string(i) + ".beta");
    }
    return true;
}

static bool load_weights(piper_tts_context* ctx, const char* path) {
    auto& hp = ctx->hp;
    auto& w = ctx->w;
    tl_missing_tensors = 0;

    // Pass 1: metadata
    gguf_context* meta = core_gguf::open_metadata(path);
    if (!meta)
        return false;

    hp.hidden_channels = core_gguf::kv_u32(meta, "piper.hidden_channels", hp.hidden_channels);
    hp.inter_channels = core_gguf::kv_u32(meta, "piper.inter_channels", hp.inter_channels);
    hp.filter_channels = core_gguf::kv_u32(meta, "piper.filter_channels", hp.filter_channels);
    hp.n_heads = core_gguf::kv_u32(meta, "piper.n_heads", hp.n_heads);
    hp.head_dim = core_gguf::kv_u32(meta, "piper.head_dim", hp.head_dim);
    hp.n_layers_enc = core_gguf::kv_u32(meta, "piper.n_layers_enc", hp.n_layers_enc);
    hp.n_flow_blocks = core_gguf::kv_u32(meta, "piper.n_flow_blocks", hp.n_flow_blocks);
    hp.n_wn_layers = core_gguf::kv_u32(meta, "piper.n_wn_layers", hp.n_wn_layers);
    hp.wn_kernel_size = core_gguf::kv_u32(meta, "piper.wn_kernel_size", hp.wn_kernel_size);
    hp.n_upsample_stages = core_gguf::kv_u32(meta, "piper.n_upsample_stages", hp.n_upsample_stages);
    hp.upsample_initial_channel =
        core_gguf::kv_u32(meta, "piper.upsample_initial_channel", hp.upsample_initial_channel);
    hp.num_symbols = core_gguf::kv_u32(meta, "piper.num_symbols", hp.num_symbols);
    hp.num_speakers = core_gguf::kv_u32(meta, "piper.num_speakers", hp.num_speakers);
    hp.speaker_names = core_gguf::kv_str_array(meta, "piper.speaker_names");
    if (hp.speaker_names.size() != hp.num_speakers)
        hp.speaker_names.clear();
    hp.sample_rate = core_gguf::kv_u32(meta, "piper.sample_rate", hp.sample_rate);
    hp.n_sdp_flows = core_gguf::kv_u32(meta, "piper.n_sdp_flows", hp.n_sdp_flows);
    hp.sdp_num_bins = core_gguf::kv_u32(meta, "piper.sdp_num_bins", hp.sdp_num_bins);
    hp.n_sdp_dds_layers = core_gguf::kv_u32(meta, "piper.n_sdp_dds_layers", hp.n_sdp_dds_layers);
    hp.n_sdp_main_dds_layers = core_gguf::kv_u32(meta, "piper.n_sdp_main_dds_layers", hp.n_sdp_main_dds_layers);
    hp.noise_scale = core_gguf::kv_f32(meta, "piper.noise_scale", hp.noise_scale);
    hp.length_scale = core_gguf::kv_f32(meta, "piper.length_scale", hp.length_scale);
    hp.noise_w = core_gguf::kv_f32(meta, "piper.noise_w", hp.noise_w);
    auto frontend = core_gguf::kv_str(meta, "piper.frontend", "");
    hp.nano = frontend == "sano-mms";
    hp.mms = hp.nano || frontend == "mms";
    hp.espeak_voice = core_gguf::kv_str(meta, "piper.espeak_voice", "en-us");
    hp.phoneme_id_map_json = core_gguf::kv_str(meta, "piper.phoneme_id_map", "{}");

    // Read upsample rates/kernels
    hp.upsample_rates.resize(hp.n_upsample_stages);
    hp.upsample_kernels.resize(hp.n_upsample_stages);
    for (uint32_t i = 0; i < hp.n_upsample_stages; i++) {
        char key[64];
        snprintf(key, sizeof(key), "piper.upsample_rate.%u", i);
        hp.upsample_rates[i] = core_gguf::kv_u32(meta, key, 8);
        snprintf(key, sizeof(key), "piper.upsample_kernel.%u", i);
        hp.upsample_kernels[i] = core_gguf::kv_u32(meta, key, 16);
    }

    core_gguf::free_metadata(meta);

    // Parse phoneme ID map
    if (!parse_phoneme_id_map(hp.phoneme_id_map_json, ctx->pmap)) {
        fprintf(stderr, "piper_tts: failed to parse phoneme_id_map\n");
        return false;
    }

    // Pass 2: load weights
    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(path, hp.nano ? ctx->backend_cpu : ctx->backend, "piper", wl)) {
        return false;
    }
    ctx->w_ctx = wl.ctx;
    ctx->w_buf = wl.buf;

    if (hp.nano)
        return hp.sample_rate == 24000 && hp.n_upsample_stages == 0;
    auto& tensors = wl.tensors;

    // ── Text encoder ──
    w.emb = require_tensor(tensors, "enc_p.emb.weight");
    w.proj_w = require_tensor(tensors, "enc_p.proj.weight");
    w.proj_b = require_tensor(tensors, "enc_p.proj.bias");
    if (!w.emb || !w.proj_w)
        return false;

    w.enc_layers.resize(hp.n_layers_enc);
    for (uint32_t i = 0; i < hp.n_layers_enc; i++) {
        auto& l = w.enc_layers[i];
        std::string p = "enc_p.encoder.attn_layers." + std::to_string(i);
        l.conv_q_w = require_tensor(tensors, p + ".conv_q.weight");
        l.conv_q_b = require_tensor(tensors, p + ".conv_q.bias");
        l.conv_k_w = require_tensor(tensors, p + ".conv_k.weight");
        l.conv_k_b = require_tensor(tensors, p + ".conv_k.bias");
        l.conv_v_w = require_tensor(tensors, p + ".conv_v.weight");
        l.conv_v_b = require_tensor(tensors, p + ".conv_v.bias");
        l.conv_o_w = require_tensor(tensors, p + ".conv_o.weight");
        l.conv_o_b = require_tensor(tensors, p + ".conv_o.bias");
        l.emb_rel_k = require_tensor(tensors, p + ".emb_rel_k");
        l.emb_rel_v = require_tensor(tensors, p + ".emb_rel_v");

        std::string np = "enc_p.encoder.norm_layers_1." + std::to_string(i);
        l.norm1_g = require_tensor(tensors, np + ".gamma");
        l.norm1_b = require_tensor(tensors, np + ".beta");

        std::string fp = "enc_p.encoder.ffn_layers." + std::to_string(i);
        l.ffn_c1_w = require_tensor(tensors, fp + ".conv_1.weight");
        l.ffn_c1_b = require_tensor(tensors, fp + ".conv_1.bias");
        l.ffn_c2_w = require_tensor(tensors, fp + ".conv_2.weight");
        l.ffn_c2_b = require_tensor(tensors, fp + ".conv_2.bias");

        std::string n2p = "enc_p.encoder.norm_layers_2." + std::to_string(i);
        l.norm2_g = require_tensor(tensors, n2p + ".gamma");
        l.norm2_b = require_tensor(tensors, n2p + ".beta");
    }

    // ── SDP ──
    w.dp_pre_w = require_tensor(tensors, "dp.pre.weight");
    w.dp_pre_b = require_tensor(tensors, "dp.pre.bias");
    w.dp_proj_w = require_tensor(tensors, "dp.proj.weight");
    w.dp_proj_b = require_tensor(tensors, "dp.proj.bias");
    w.dp_flow0_m = require_tensor(tensors, "dp.flows.0.m");
    w.dp_flow0_logs = try_tensor(tensors, "dp.flows.0.logs");
    if (!w.dp_flow0_logs)
        fprintf(stderr, "piper_tts: this file lacks a scale of the durations and speaks at a wrong speed; convert the "
                        "voice again with models/convert-piper-to-gguf.py\n");

    // SDP main DDSConv
    load_dds_conv(tensors, "dp.convs.convs_sep", hp.n_sdp_main_dds_layers, w.dp_convs);

    // SDP ConvFlow layers (at indices 3, 5, 7, ...)
    w.dp_flows.resize(hp.n_sdp_flows);
    int sdp_flow_indices[] = {3, 5, 7, 9, 11}; // up to 5 flows
    for (uint32_t fi = 0; fi < hp.n_sdp_flows; fi++) {
        int idx = sdp_flow_indices[fi];
        auto& cf = w.dp_flows[fi];
        std::string p = "dp.flows." + std::to_string(idx);
        cf.pre_w = require_tensor(tensors, p + ".pre.weight");
        cf.pre_b = require_tensor(tensors, p + ".pre.bias");
        cf.proj_w = require_tensor(tensors, p + ".proj.weight");
        cf.proj_b = require_tensor(tensors, p + ".proj.bias");

        // DDSConv inside this ConvFlow
        cf.dds.layers.resize(hp.n_sdp_dds_layers);
        for (uint32_t di = 0; di < hp.n_sdp_dds_layers; di++) {
            auto& dl = cf.dds.layers[di];
            std::string dp = p + ".convs";
            dl.conv_sep_w = require_tensor(tensors, dp + ".convs_sep." + std::to_string(di) + ".weight");
            dl.conv_sep_b = require_tensor(tensors, dp + ".convs_sep." + std::to_string(di) + ".bias");
            dl.conv_1x1_w = require_tensor(tensors, dp + ".convs_1x1." + std::to_string(di) + ".weight");
            dl.conv_1x1_b = require_tensor(tensors, dp + ".convs_1x1." + std::to_string(di) + ".bias");
            dl.norm1_g = require_tensor(tensors, dp + ".norms_1." + std::to_string(di) + ".gamma");
            dl.norm1_b = require_tensor(tensors, dp + ".norms_1." + std::to_string(di) + ".beta");
            dl.norm2_g = require_tensor(tensors, dp + ".norms_2." + std::to_string(di) + ".gamma");
            dl.norm2_b = require_tensor(tensors, dp + ".norms_2." + std::to_string(di) + ".beta");
        }
    }

    // ── Residual Coupling Flow ──
    w.flow_blocks.resize(hp.n_flow_blocks);
    int flow_indices[] = {0, 2, 4, 6, 8, 10}; // even indices
    for (uint32_t fi = 0; fi < hp.n_flow_blocks; fi++) {
        int idx = flow_indices[fi];
        auto& fb = w.flow_blocks[fi];
        std::string p = "flow.flows." + std::to_string(idx);
        fb.pre_w = require_tensor(tensors, p + ".pre.weight");
        fb.pre_b = require_tensor(tensors, p + ".pre.bias");
        fb.post_w = require_tensor(tensors, p + ".post.weight");
        fb.post_b = require_tensor(tensors, p + ".post.bias");

        fb.cond_w = fb.cond_b = nullptr;
        if (hp.num_speakers > 1) {
            fb.cond_w = require_tensor(tensors, p + ".enc.cond_layer.weight");
            fb.cond_b = require_tensor(tensors, p + ".enc.cond_layer.bias");
        }

        fb.wn.resize(hp.n_wn_layers);
        for (uint32_t wi = 0; wi < hp.n_wn_layers; wi++) {
            auto& wn = fb.wn[wi];
            std::string ep = p + ".enc";
            wn.in_w = require_tensor(tensors, ep + ".in_layers." + std::to_string(wi) + ".weight");
            wn.in_b = require_tensor(tensors, ep + ".in_layers." + std::to_string(wi) + ".bias");
            wn.res_w = require_tensor(tensors, ep + ".res_skip_layers." + std::to_string(wi) + ".weight");
            wn.res_b = require_tensor(tensors, ep + ".res_skip_layers." + std::to_string(wi) + ".bias");
        }
    }

    // ── Speakers ──
    w.spk_emb = w.dp_cond_w = w.dp_cond_b = w.dec_cond_w = w.dec_cond_b = nullptr;
    if (hp.num_speakers > 1) {
        w.spk_emb = require_tensor(tensors, "emb_g.weight");
        w.dp_cond_w = require_tensor(tensors, "dp.cond.weight");
        w.dp_cond_b = require_tensor(tensors, "dp.cond.bias");
        w.dec_cond_w = require_tensor(tensors, "dec.cond.weight");
        w.dec_cond_b = require_tensor(tensors, "dec.cond.bias");
    }

    // ── HiFi-GAN Decoder ──
    w.dec_conv_pre_w = require_tensor(tensors, "dec.conv_pre.weight");
    w.dec_conv_pre_b = require_tensor(tensors, "dec.conv_pre.bias");
    w.dec_conv_post_w = require_tensor(tensors, "dec.conv_post.weight");

    w.dec_ups.resize(hp.n_upsample_stages);
    for (uint32_t i = 0; i < hp.n_upsample_stages; i++) {
        std::string p = "dec.ups." + std::to_string(i);
        w.dec_ups[i].w = require_tensor(tensors, p + ".weight");
        w.dec_ups[i].b = require_tensor(tensors, p + ".bias");
    }

    // Kind, number and kernels of the residual blocks as the weights say: older files of high-quality voices have no
    // `piper.resblock_kernel.*`.
    const bool two_convs = tensors.count("dec.resblocks.0.convs1.0.weight") != 0;
    const std::string first = two_convs ? ".convs1." : ".convs.";
    int n_resblocks = 0;
    while (tensors.count("dec.resblocks." + std::to_string(n_resblocks) + first + "0.weight"))
        n_resblocks++;
    if (n_resblocks == 0 || hp.n_upsample_stages == 0 || n_resblocks % (int)hp.n_upsample_stages != 0) {
        fprintf(stderr, "piper_tts: %d residual blocks for %u upsampling stages\n", n_resblocks, hp.n_upsample_stages);
        return false;
    }
    hp.resblock_kernels.clear();
    w.dec_resblocks.resize(n_resblocks);
    for (int i = 0; i < n_resblocks; i++) {
        const std::string p = "dec.resblocks." + std::to_string(i);
        for (int j = 0; j < (two_convs ? 3 : 2); j++) {
            const std::string n = std::to_string(j);
            piper_resblock::step st = {};
            st.conv1_w = require_tensor(tensors, p + first + n + ".weight");
            st.conv1_b = require_tensor(tensors, p + first + n + ".bias");
            if (two_convs) {
                st.conv2_w = require_tensor(tensors, p + ".convs2." + n + ".weight");
                st.conv2_b = require_tensor(tensors, p + ".convs2." + n + ".bias");
            }
            w.dec_resblocks[i].steps.push_back(st);
        }
        const int k = (int)w.dec_resblocks[i].steps[0].conv1_w->ne[0];
        if (i < n_resblocks / (int)hp.n_upsample_stages)
            hp.resblock_kernels.push_back((uint32_t)k);
        // Dilations of piper's configurations: 1, 3, 5 with two convolutions, else 1, 2 / 2, 6 / 3, 12 for kernels 3 / 5 / 7
        const int d = (k - 1) / 2;
        for (int j = 0; j < (int)w.dec_resblocks[i].steps.size(); j++)
            w.dec_resblocks[i].steps[j].dilation = two_convs ? 2 * j + 1 : j == 0 ? d : d * (d + 1);
    }

    if (tl_missing_tensors > 0) {
        fprintf(stderr, "piper_tts: %d tensors are missing, this file cannot speak\n", tl_missing_tensors);
        return false;
    }
    return true;
}

// ── Public API ─────────────────────────────────────────────────────

struct piper_tts_params piper_tts_default_params(void) {
    struct piper_tts_params p;
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = false;
    p.noise_scale = -1.0f; // -1 = use model default
    p.length_scale = -1.0f;
    p.noise_w = -1.0f;
    p.speaker_id = 0;
    p.seed = 0;
    return p;
}

struct piper_tts_context* piper_tts_init_from_file(const char* path_model, struct piper_tts_params params) {
    auto* ctx = new piper_tts_context();
    ctx->verbosity = params.verbosity;
    ctx->n_threads = params.n_threads;

    // Backend init
    ctx->backend_cpu = core_cpu_backend::init();
    if (!ctx->backend_cpu) {
        fprintf(stderr, "piper_tts: failed to init CPU backend\n");
        delete ctx;
        return nullptr;
    }
    core_cpu_backend::set_n_threads(ctx->backend_cpu, params.n_threads);

    ctx->backend = params.use_gpu ? crispasr_init_gpu_backend(params.n_threads) : ctx->backend_cpu;
    if (!ctx->backend)
        ctx->backend = ctx->backend_cpu;
    ctx->convs.on_cpu = core_cpu_backend::is_cpu(ctx->backend);
    ctx->convs.fast = true;
    ctx->convs.n_threads = params.n_threads;

    if (!load_weights(ctx, path_model)) {
        piper_tts_free(ctx);
        return nullptr;
    }

    // Permute ConvTranspose1d weights for decomposed path
    if (!ctx->hp.nano) {
        const int n = (int)ctx->hp.n_upsample_stages;
        std::vector<ggml_tensor*> srcs(n);
        std::vector<ggml_tensor**> dsts(n);
        for (int i = 0; i < n; i++) {
            // The packed convolution has its own copy.
            srcs[i] = ctx->convs.can_transpose(ctx->w.dec_ups[i].w, (int)ctx->hp.upsample_rates[i])
                          ? nullptr
                          : ctx->w.dec_ups[i].w;
            dsts[i] = &ctx->w.dec_ups[i].w_perm;
        }
        core_convt::permute_convt1d_weights_batch(srcs.data(), dsts.data(), n, ctx->backend, &ctx->ctx_perm,
                                                  &ctx->buf_perm);
    }

    // Create backend scheduler
    {
        ggml_backend_t backends[2];
        int n_be = 0;
        backends[n_be++] = ctx->backend;
        if (ctx->backend_cpu != ctx->backend)
            backends[n_be++] = ctx->backend_cpu;
        ctx->sched = ggml_backend_sched_new(backends, nullptr, n_be, 16384, false, false);
    }

    // Apply params (use model defaults if -1)
    ctx->noise_scale = params.noise_scale >= 0 ? params.noise_scale : ctx->hp.noise_scale;
    ctx->length_scale = params.length_scale >= 0 ? params.length_scale : ctx->hp.length_scale;
    ctx->noise_w = params.noise_w >= 0 ? params.noise_w : ctx->hp.noise_w;
    ctx->speaker_id = params.speaker_id;
    ctx->seed = params.seed;
    ctx->espeak_voice = ctx->hp.espeak_voice;

    // Pre-cache all weights as F32 to avoid repeated backend_tensor_get +
    // dequant on every synthesis call. Gated by CRISPASR_PIPER_WEIGHT_CACHE
    // (default ON). Cost: ~2× model RAM (30 MB F16 → +60 MB F32 cache).
    {
        const char* env = std::getenv("CRISPASR_PIPER_WEIGHT_CACHE");
        ctx->weight_cache_enabled = !ctx->hp.nano && (!env || *env != '0');
    }
    if (ctx->weight_cache_enabled && ctx->w_ctx) {
        int n_cached = 0;
        size_t bytes_cached = 0;
        // Walk all tensors in the weight context and cache them as F32.
        for (ggml_tensor* t = ggml_get_first_tensor(ctx->w_ctx); t; t = ggml_get_next_tensor(ctx->w_ctx, t)) {
            const int64_t n = ggml_nelements(t);
            std::vector<float> f32(n);
            const size_t nbytes = ggml_nbytes(t);
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(t, f32.data(), 0, nbytes);
            } else {
                std::vector<uint8_t> raw(nbytes);
                ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
                const auto to_float = ggml_get_type_traits(t->type)->to_float;
                if (to_float)
                    to_float(raw.data(), f32.data(), n);
            }
            bytes_cached += n * sizeof(float);
            ctx->weight_cache[t] = std::move(f32);
            n_cached++;
        }
        if (ctx->verbosity >= 1)
            fprintf(stderr, "piper_tts: cached %d tensors (%.1f MB F32) for fast CPU path\n", n_cached,
                    (double)bytes_cached / (1024.0 * 1024.0));
    }

    if (ctx->verbosity >= 1 && ctx->hp.nano) {
        fprintf(stderr, "piper_tts: loaded %s (sano MMS, 24000 Hz)\n", path_model);
    } else if (ctx->verbosity >= 1) {
        fprintf(stderr,
                "piper_tts: loaded %s (hidden=%u, enc=%u layers, "
                "flow=%u blocks, sr=%u, speakers=%u)\n",
                path_model, ctx->hp.hidden_channels, ctx->hp.n_layers_enc, ctx->hp.n_flow_blocks, ctx->hp.sample_rate,
                ctx->hp.num_speakers);
    }

    return ctx;
}

void piper_tts_free(struct piper_tts_context* ctx) {
    if (!ctx)
        return;
    if (ctx->sched)
        ggml_backend_sched_free(ctx->sched);
    if (ctx->buf_perm)
        ggml_backend_buffer_free(ctx->buf_perm);
    if (ctx->ctx_perm)
        ggml_free(ctx->ctx_perm);
    if (ctx->w_buf)
        core_gguf::release_weight_buffer(ctx->w_buf);
    if (ctx->w_ctx)
        ggml_free(ctx->w_ctx);
    if (ctx->backend && ctx->backend != ctx->backend_cpu)
        ggml_backend_free(ctx->backend);
    if (ctx->backend_cpu)
        ggml_backend_free(ctx->backend_cpu);
    delete ctx;
}

int piper_tts_synthesize(struct piper_tts_context* ctx, const char* text, float** pcm_out, int* sample_rate_out) {
    if (!ctx || !text || !pcm_out)
        return 0;

    if (ctx->hp.mms)
        return piper_tts_synthesize_phonemes(ctx, text, pcm_out, sample_rate_out);

    // 1. Phonemize
    std::string ipa;
    if (!phonemize_espeak(ctx->espeak_voice, text, ipa)) {
        fprintf(stderr, "piper_tts: phonemization failed for '%s'\n", text);
        return 0;
    }
    if (ctx->verbosity >= 2) {
        fprintf(stderr, "piper_tts: IPA: %s\n", ipa.c_str());
    }

    return piper_tts_synthesize_phonemes(ctx, ipa.c_str(), pcm_out, sample_rate_out);
}

int piper_tts_synthesize_phonemes(struct piper_tts_context* ctx, const char* ipa_phonemes, float** pcm_out,
                                  int* sample_rate_out) {
    if (!ctx || !ipa_phonemes || !pcm_out)
        return 0;
    if (ctx->w.spk_emb && (ctx->speaker_id < 0 || ctx->speaker_id >= (int)ctx->w.spk_emb->ne[1])) {
        fprintf(stderr, "piper_tts: no speaker %d, this voice has 0 to %d\n", ctx->speaker_id,
                (int)ctx->w.spk_emb->ne[1] - 1);
        return 0;
    }

    piper_tts_bench_stage _bs_synth("synthesize");

    // 1. Encode phonemes to IDs
    std::vector<int64_t> phoneme_ids = encode_phonemes(ipa_phonemes, ctx->pmap, ctx->hp.mms, ctx->hp.nano);
    if (ctx->hp.mms && phoneme_ids.size() <= 1)
        return 0;
    int T = (int)phoneme_ids.size();
    dump_stage_i64(ctx, "phoneme_ids", phoneme_ids.data(), phoneme_ids.size());

    if (ctx->verbosity >= 2) {
        fprintf(stderr, "piper_tts: %d phoneme IDs\n", T);
    }

    if (ctx->hp.nano) {
        try {
            sano_mms::Network net(ctx->w_ctx, ctx->backend_cpu);
            auto dump = [ctx](const char* name, const sano_mms::Vec& x) { dump_stage(ctx, name, x.data(), x.size()); };
            auto audio = net.synth(phoneme_ids, ctx->length_scale, ctx->seed ? ctx->seed : 7, dump);
            if (audio.empty())
                return 0;
            dump("audio", audio);
            *pcm_out = static_cast<float*>(malloc(audio.size() * sizeof(float)));
            if (!*pcm_out)
                return 0;
            memcpy(*pcm_out, audio.data(), audio.size() * sizeof(float));
            if (sample_rate_out)
                *sample_rate_out = ctx->hp.sample_rate;
            return int(audio.size());
        } catch (const std::exception& e) {
            fprintf(stderr, "piper_tts: %s\n", e.what());
            return 0;
        }
    }

    g_piper_ctx = ctx;
    // 2. Text encoder
    std::vector<float> enc_out, enc_mean, enc_logvar;
    {
        piper_tts_bench_stage _bs("text_encoder");
        text_encoder_forward(ctx, phoneme_ids, enc_out, enc_mean, enc_logvar);
    }

    int C = (int)ctx->hp.inter_channels;

    if (enc_mean.empty()) {
        fprintf(stderr, "piper_tts: text encoder produced empty output\n");
        return 0;
    }

    if (ctx->verbosity >= 2) {
        fprintf(stderr, "piper_tts: enc_mean size=%zu, enc_logvar size=%zu\n", enc_mean.size(), enc_logvar.size());
        if (!enc_mean.empty()) {
            fprintf(stderr, "piper_tts: enc_mean[0:4] = %.4f %.4f %.4f %.4f\n", enc_mean[0], enc_mean[1], enc_mean[2],
                    enc_mean[3]);
        }
    }

    // 3. Duration prediction — SDP takes raw encoder output, not projected mean
    std::vector<float> log_dur;
    {
        piper_tts_bench_stage _bs("duration_predict");
        sdp_forward(ctx, enc_out, T, ctx->noise_w, log_dur);
    }

    // Convert log-durations to integer durations
    std::vector<int> durations(T);
    int total_dur = 0;
    for (int t = 0; t < T; t++) {
        int d = (int)ceilf(expf(log_dur[t]) * ctx->length_scale);
        if (d < 1)
            d = 1;
        durations[t] = d;
        total_dur += d;
    }

    // Dump durations as float for comparison
    {
        std::vector<float> dur_f(T);
        for (int t = 0; t < T; t++)
            dur_f[t] = (float)durations[t];
        dump_stage(ctx, "durations", dur_f.data(), dur_f.size());
    }

    if (ctx->verbosity >= 2) {
        fprintf(stderr, "piper_tts: total duration = %d frames\n", total_dur);
    }

    // 4. Expand encoder outputs by duration alignment
    std::vector<float> z_mean, z_logvar;
    duration_align(enc_mean, durations, C, T, z_mean);
    duration_align(enc_logvar, durations, C, T, z_logvar);

    // 5. Sample latent z ~ N(mean, exp(logvar) * noise_scale)
    int T_latent = total_dur;
    std::vector<float> z(C * T_latent);
    {
        std::mt19937 gen(ctx->seed ? ctx->seed + 2 : (uint32_t)std::random_device()());
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (int i = 0; i < C * T_latent; i++) {
            float noise = dist(gen) * ctx->noise_scale;
            z[i] = z_mean[i] + noise * expf(z_logvar[i]);
        }
    }
    dump_stage(ctx, "z_p", z.data(), z.size());

    // 6. Residual coupling flow (inverse)
    {
        piper_tts_bench_stage _bs("flow_inverse");
        flow_inverse(ctx, z, T_latent);
    }
    dump_stage(ctx, "z_dec", z.data(), z.size());

    // 7. HiFi-GAN decode
    std::vector<float> pcm;
    {
        piper_tts_bench_stage _bs("hifigan_decode");
        if (!hifigan_decode(ctx, z, T_latent, pcm)) {
            g_piper_ctx = nullptr;
            return 0;
        }
    }
    dump_stage(ctx, "audio", pcm.data(), pcm.size());

    // 8. Return PCM
    int n_samples = (int)pcm.size();
    *pcm_out = (float*)malloc(n_samples * sizeof(float));
    memcpy(*pcm_out, pcm.data(), n_samples * sizeof(float));
    if (sample_rate_out)
        *sample_rate_out = (int)ctx->hp.sample_rate;

    if (ctx->verbosity >= 1) {
        float dur_sec = (float)n_samples / (float)ctx->hp.sample_rate;
        fprintf(stderr, "piper_tts: synthesized %.2f s (%d samples @ %u Hz)\n", dur_sec, n_samples,
                ctx->hp.sample_rate);
    }

    g_piper_ctx = nullptr;
    return n_samples;
}

void piper_tts_set_language(struct piper_tts_context* ctx, const char* espeak_voice) {
    if (!ctx || !espeak_voice)
        return;
    // "en" is British to espeak: keep the accent a voice was trained with unless another one is named.
    const std::string wanted = espeak_voice, base = crispasr::espeak_base_language(wanted);
    const bool region = wanted != base && wanted != base + "-" + base;
    if (!region && base == crispasr::espeak_base_language(ctx->hp.espeak_voice))
        ctx->espeak_voice = ctx->hp.espeak_voice;
    else
        ctx->espeak_voice = wanted;
}

void piper_tts_set_noise_scale(struct piper_tts_context* ctx, float v) {
    if (ctx)
        ctx->noise_scale = v;
}

void piper_tts_set_length_scale(struct piper_tts_context* ctx, float v) {
    if (ctx)
        ctx->length_scale = v;
}

void piper_tts_set_noise_w(struct piper_tts_context* ctx, float v) {
    if (ctx)
        ctx->noise_w = v;
}

void piper_tts_set_speaker_id(struct piper_tts_context* ctx, int id) {
    if (ctx)
        ctx->speaker_id = id;
}

int piper_tts_sample_rate(const struct piper_tts_context* ctx) {
    return ctx ? (int)ctx->hp.sample_rate : 22050;
}

int piper_tts_num_speakers(const struct piper_tts_context* ctx) {
    return ctx ? (int)ctx->hp.num_speakers : 1;
}

const char* piper_tts_get_speaker_name(const struct piper_tts_context* ctx, int speaker_id) {
    if (!ctx || speaker_id < 0 || speaker_id >= (int)ctx->hp.speaker_names.size())
        return nullptr;
    return ctx->hp.speaker_names[speaker_id].c_str();
}

int piper_tts_set_speaker_by_name(struct piper_tts_context* ctx, const char* name) {
    if (!ctx || !name)
        return -2;
    for (size_t i = 0; i < ctx->hp.speaker_names.size(); i++) {
        if (ctx->hp.speaker_names[i] == name) {
            ctx->speaker_id = (int)i;
            return 0;
        }
    }
    return -2;
}

const char* piper_tts_espeak_voice(const struct piper_tts_context* ctx) {
    return ctx ? ctx->espeak_voice.c_str() : "en-us";
}

bool piper_tts_has_espeak(void) {
    // Built-in English G2P is always available (LTS rules, no deps).
    // This function now reports whether ANY phonemization path works,
    // not just espeak-ng specifically.
    return true;
}

void piper_tts_set_g2p_dict(const char* source) {
    std::lock_guard<std::mutex> g(g_g2p_mu);
    g_g2p_dict_source = source ? source : "";
    // If source changed, force reload on next use
    if (!g_g2p_dict_source.empty()) {
        g_g2p_tried = false;
        g_g2p_ctx.dict.entries.clear();
        g_g2p_ctx.dict.loaded = false;
    }
}

void piper_tts_set_dump_dir(struct piper_tts_context* ctx, const char* dir) {
    if (ctx && dir)
        ctx->dump_dir = dir;
}
