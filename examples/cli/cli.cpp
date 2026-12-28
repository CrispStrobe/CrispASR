#include "common.h"
#include "common-crispasr.h"

#include "crispasr.h"
#include "grammar-parser.h"
#include "whisper_params.h"       // struct whisper_params (shared with crispasr_*)
#include "crispasr_backend.h"     // crispasr_run_backend() dispatch entry point
#include "crispasr_cpu_isa.h"     // fail-fast on build-vs-host ISA mismatch (#380)
#include "crispasr_diagnostics.h" // --version / --diagnostics + verbose banner (#31)
#include "crispasr_consent_record.h"
#include "crispasr_diarize_cli.h"      // crispasr_apply_diarize / pyannote cache (#107)
#include "crispasr_speaker_embedder.h" // pluggable speaker embedder (#107 P3)
#include "crispasr_stream_punc.h"      // streaming punctuation mode helpers (#112)
#include "crispasr_cache.h"            // crispasr_cache::ensure_cached_file (for --hf-repo, #128)
#include "core/asr_sensitivity.h"      // --sensitivity presets (PLAN.md §W7)
#include "core/crispasr_wav_format.h"  // --wav-format validation (CRVS05)
#include "core/parakeet_gguf.h"
#include "core/cli_gpu_pref.h"
#include "core/ggml_cpu_backend.h" // CPU-backend probe — fail fast when no module loads (#405)
#include "core/gpu_backend_pref.h" // crispasr_set_gpu_backend_pref (#214)
#include "core/win_compat.h"       // setenv/unsetenv shims for MSVC
#include "crispasr_model_mgr_cli.h"
#include "crispasr_model_registry.h"
#include "crispasr_suitability.h"
#include "crispasr_translate_llm.h" // translation-LLM names (--translate-model)
#include "crispasr_output.h"        // crispasr_make_disp_segments — split-on-punct (#29)
#include "crispasr_server.h"        // crispasr_run_server()
#include "crispasr_turns_cli.h"
#include "crispasr_vad_cli.h"  // crispasr_resolve_vad_model — auto-DL silero (#33)
#include "text_lid_dispatch.h" // text LID dispatcher for --lid-on-transcript (fastText or CLD3)

#include <cmath>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
#include <cstring>
#include <cfloat>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

// helper function to replace substrings
static void replace_all(std::string& s, const std::string& search, const std::string& replace) {
    for (size_t pos = 0;; pos += replace.length()) {
        pos = s.find(search, pos);
        if (pos == std::string::npos)
            break;
        s.erase(pos, search.length());
        s.insert(pos, replace);
    }
}

#if 0  // Moved to whisper_params.h for sharing with crispasr backend dispatch.
// command-line parameters
struct whisper_params {
    int32_t n_threads     = std::min(4, (int32_t) std::thread::hardware_concurrency());
    int32_t n_processors  = 1;
    int32_t offset_t_ms   = 0;
    int32_t offset_n      = 0;
    int32_t duration_ms   = 0;
    int32_t progress_step = 5;
    int32_t max_context   = -1;
    int32_t max_len       = 0;
    bool    split_on_punct = false;
    int32_t best_of       = whisper_full_default_params(CRISPASR_SAMPLING_GREEDY).greedy.best_of;
    int32_t beam_size     = whisper_full_default_params(CRISPASR_SAMPLING_BEAM_SEARCH).beam_search.beam_size;
    int32_t audio_ctx     = 0;

    float word_thold      =  0.01f;
    float entropy_thold   =  2.40f;
    float logprob_thold   = -1.00f;
    float no_speech_thold =  0.6f;
    float grammar_penalty = 100.0f;
    bool grammar_strict   = false;
    float temperature     = 0.0f;
    float temperature_inc = 0.2f;

    bool debug_mode      = false;
    bool translate       = false;
    bool detect_language = false;
    bool diarize         = false;
    bool tinydiarize     = false;
    bool split_on_word   = false;
    bool no_fallback     = false;
    bool output_txt      = false;
    bool output_vtt      = false;
    bool output_srt      = false;
    bool output_wts      = false;
    bool output_csv      = false;
    bool output_jsn      = false;
    bool output_jsn_full = false;
    bool output_lrc      = false;
    bool no_prints       = false;
    bool print_special   = false;
    bool print_colors    = false;
    bool print_confidence= false;
    bool print_progress  = false;
    bool no_timestamps   = false;
    bool log_score       = false;
    bool use_gpu         = true;
    bool flash_attn      = true;
    int32_t gpu_device   = 0;
    bool suppress_nst    = false;
    bool carry_initial_prompt = false;

    std::string language  = "en";
    std::string prompt;
    std::string font_path = "/System/Library/Fonts/Supplemental/Courier New Bold.ttf";
    std::string model     = "models/ggml-base.en.bin";
    std::string grammar;
    std::string grammar_rule;

    // [TDRZ] speaker turn string
    std::string tdrz_speaker_turn = " [SPEAKER_TURN]"; // TODO: set from command line

    // A regular expression that matches tokens to suppress
    std::string suppress_regex;

    std::string openvino_encode_device = "CPU";

    std::string dtw = "";

    std::vector<std::string> fname_inp = {};
    std::vector<std::string> fname_out = {};

    grammar_parser::parse_state grammar_parsed;

    // Voice Activity Detection (VAD) parameters
    bool        vad           = false;
    std::string vad_model     = "";
    float       vad_threshold = 0.5f;
    int         vad_min_speech_duration_ms = 250;
    int         vad_min_silence_duration_ms = 100;
    float       vad_max_speech_duration_s = FLT_MAX;
    int         vad_speech_pad_ms = 30;
    float       vad_samples_overlap = 0.1f;
};
#endif // moved to whisper_params.h

static void whisper_print_usage(int argc, char** argv, const whisper_params& params, FILE* out);

static char* whisper_param_turn_lowercase(char* in) {
    int string_len = strlen(in);
    for (int i = 0; i < string_len; i++) {
        *(in + i) = tolower((unsigned char)*(in + i));
    }
    return in;
}

static char* requires_value_error(const std::string& arg) {
    fprintf(stderr, "error: argument %s requires value\n", arg.c_str());
    exit(0);
}

static bool parse_auto_quant_spec(const std::string& spec, std::string& base, std::string& quant) {
    const size_t pos = spec.find(':');
    if (pos == std::string::npos)
        return false;
    const std::string prefix = spec.substr(0, pos);
    if (prefix != "auto" && prefix != "default")
        return false;
    const std::string suffix = spec.substr(pos + 1);
    if (suffix.empty())
        return false;
    base = prefix;
    quant = suffix;
    return true;
}

static bool is_auto_model_arg(const std::string& model) {
    return model == "auto" || model == "default";
}

static void print_resolve_preview(const char* label, const CrispasrResolvePreview& preview) {
    fprintf(stderr, "%s:\n", label);
    fprintf(stderr, "  requested: %s\n", preview.requested.c_str());
    if (!preview.backend.empty())
        fprintf(stderr, "  backend:   %s\n", preview.backend.c_str());
    if (preview.unresolved) {
        fprintf(stderr, "  status:    unresolved\n");
        return;
    }
    if (preview.matched_registry) {
        fprintf(stderr, "  registry:  %s\n", preview.filename.c_str());
        fprintf(stderr, "  url:       %s\n", preview.url.c_str());
        if (!preview.approx_size.empty())
            fprintf(stderr, "  size:      %s\n", preview.approx_size.c_str());
    }
    if (preview.exists_locally) {
        fprintf(stderr, "  status:    cached/local\n");
    } else if (preview.would_download) {
        fprintf(stderr, "  status:    would download\n");
    } else {
        fprintf(stderr, "  status:    resolved\n");
    }
    fprintf(stderr, "  path:      %s\n", preview.resolved_path.c_str());
}

static bool whisper_params_parse_arg_general(int argc, char** argv, int& i, whisper_params& params) {
    std::string arg = argv[i];
#define ARGV_NEXT (((i + 1) < argc) ? argv[++i] : requires_value_error(arg))

    if (arg == "-t" || arg == "--threads") {
        params.n_threads = std::stoi(ARGV_NEXT);
    } else if (arg == "-p" || arg == "--processors") {
        params.n_processors = std::stoi(ARGV_NEXT);
    } else if (arg == "-ot" || arg == "--offset-t") {
        params.offset_t_ms = std::stoi(ARGV_NEXT);
    } else if (arg == "-on" || arg == "--offset-n") {
        params.offset_n = std::stoi(ARGV_NEXT);
    } else if (arg == "-d" || arg == "--duration") {
        params.duration_ms = std::stoi(ARGV_NEXT);
    } else if (arg == "-mc" || arg == "--max-context") {
        params.max_context = std::stoi(ARGV_NEXT);
    } else if (arg == "-ml" || arg == "--max-len") {
        params.max_len = std::stoi(ARGV_NEXT);
    } else if (arg == "-sp" || arg == "--split-on-punct") {
        params.split_on_punct = true;
    } else if (arg == "--no-split-cjk") {
        params.split_cjk = false;
    } else if (arg == "--no-cjk-length-split") {
        params.cjk_length_split = false;
    } else if (arg == "-bo" || arg == "--best-of") {
        params.best_of = std::stoi(ARGV_NEXT);
    } else if (arg == "-bs" || arg == "--beam-size") {
        params.beam_size = std::stoi(ARGV_NEXT);
    } else if (arg == "-ac" || arg == "--audio-ctx") {
        params.audio_ctx = std::stoi(ARGV_NEXT);
    } else if (arg == "-wt" || arg == "--word-thold") {
        params.word_thold = std::stof(ARGV_NEXT);
    } else if (arg == "--sensitivity") {
        // PLAN.md §W7. Applied HERE, in argv order, so a later explicit -et /
        // -lpt / -nth on the same command line overrides it — and an EARLIER
        // one is deliberately overridden by the preset, which is the same
        // last-flag-wins rule every other option in this parser follows.
        const std::string name = ARGV_NEXT;
        core_sensitivity::Preset p;
        if (!core_sensitivity::parse_preset(name, p)) {
            fprintf(stderr, "error: unknown --sensitivity '%s' (expected: %s)\n", name.c_str(),
                    core_sensitivity::preset_list());
            // exit rather than `return false`: this parser is a chain of
            // "did I handle this arg" helpers, so returning false means
            // UNHANDLED — the caller would then print "unknown argument:
            // --sensitivity", which is wrong (the flag is known, its value is
            // not) and dump the full usage over the real message. Non-zero
            // because a mistyped preset silently decoding at the wrong
            // thresholds is exactly what this flag exists to prevent.
            exit(1);
        }
        const auto t = core_sensitivity::preset(p);
        params.entropy_thold = t.entropy_thold;
        params.logprob_thold = t.logprob_thold;
        params.no_speech_thold = t.no_speech_thold;
        params.temperature_inc = t.temperature_inc;
    } else if (arg == "-et" || arg == "--entropy-thold") {
        params.entropy_thold = std::stof(ARGV_NEXT);
    } else if (arg == "-lpt" || arg == "--logprob-thold") {
        params.logprob_thold = std::stof(ARGV_NEXT);
    } else if (arg == "-nth" || arg == "--no-speech-thold") {
        params.no_speech_thold = std::stof(ARGV_NEXT);
    } else if (arg == "-tp" || arg == "--temperature") {
        params.temperature = std::stof(ARGV_NEXT);
        params.temperature_explicit = true;
    } else if (arg == "--seed") {
        params.seed = (uint64_t)std::stoull(ARGV_NEXT);
    } else if (arg == "-tpi" || arg == "--temperature-inc") {
        params.temperature_inc = std::stof(ARGV_NEXT);
    } else if (arg == "-debug" || arg == "--debug-mode") {
        params.debug_mode = true;
    } else if (arg == "-tr" || arg == "--translate") {
        params.translate = true;
    } else if (arg == "-di" || arg == "--diarize") {
        params.diarize = true;
    } else if (arg == "--no-speaker-labels") {
        params.no_speaker_labels = true;
    } else if (arg == "-tdrz" || arg == "--tinydiarize") {
        params.tinydiarize = true;
    } else if (arg == "-sow" || arg == "--split-on-word") {
        params.split_on_word = true;
    } else if (arg == "-nf" || arg == "--no-fallback") {
        params.no_fallback = true;
    } else if (arg == "-f" || arg == "--file") {
        params.fname_inp.emplace_back(ARGV_NEXT);
    } else if (arg == "-ng" || arg == "--no-gpu") {
        params.use_gpu = false;
    } else if (arg == "-fa" || arg == "--flash-attn") {
        params.flash_attn = true;
    } else if (arg == "-nfa" || arg == "--no-flash-attn") {
        params.flash_attn = false;
    } else if (arg == "-sns" || arg == "--suppress-nst") {
        params.suppress_nst = true;
    } else if (arg == "--suppress-regex") {
        params.suppress_regex = ARGV_NEXT;
    } else if (arg == "--grammar") {
        params.grammar = ARGV_NEXT;
    } else if (arg == "--grammar-rule") {
        params.grammar_rule = ARGV_NEXT;
    } else if (arg == "--grammar-penalty") {
        params.grammar_penalty = std::stof(ARGV_NEXT);
    } else if (arg == "--grammar-strict") {
        params.grammar_strict = true;
    } else {
        return false;
    }
    return true;
#undef ARGV_NEXT
}

static bool whisper_params_parse_arg_output(int argc, char** argv, int& i, whisper_params& params) {
    std::string arg = argv[i];
#define ARGV_NEXT (((i + 1) < argc) ? argv[++i] : requires_value_error(arg))

    if (arg == "-otxt" || arg == "--output-txt") {
        params.output_txt = true;
    } else if (arg == "-ovtt" || arg == "--output-vtt") {
        params.output_vtt = true;
    } else if (arg == "-osrt" || arg == "--output-srt") {
        params.output_srt = true;
    } else if (arg == "-owts" || arg == "--output-words") {
        params.output_wts = true;
    } else if (arg == "-olrc" || arg == "--output-lrc") {
        params.output_lrc = true;
    } else if (arg == "-fp" || arg == "--font-path") {
        params.font_path = ARGV_NEXT;
    } else if (arg == "-ocsv" || arg == "--output-csv") {
        params.output_csv = true;
    } else if (arg == "-oj" || arg == "--output-json") {
        params.output_jsn = true;
    } else if (arg == "-ojf" || arg == "--output-json-full") {
        params.output_jsn_full = params.output_jsn = true;
    } else if (arg == "-of" || arg == "--output-file") {
        params.fname_out.emplace_back(ARGV_NEXT);
    } else if (arg == "-np" || arg == "--no-prints") {
        params.no_prints = true;
    } else if (arg == "-v" || arg == "--verbose") {
        params.verbose = true;
#if defined(_WIN32)
        _putenv_s("GGML_VK_PIPELINE_CACHE_DEBUG", "1");
        _putenv_s("GGML_CUDA_DEBUG", "1");
#else
        setenv("GGML_VK_PIPELINE_CACHE_DEBUG", "1", /*overwrite=*/0);
        setenv("GGML_CUDA_DEBUG", "1", /*overwrite=*/0);
#endif
    } else if (arg == "-ps" || arg == "--print-special") {
        params.print_special = true;
    } else if (arg == "-pc" || arg == "--print-colors") {
        params.print_colors = true;
    } else if (arg == "--print-confidence") {
        params.print_confidence = true;
    } else if (arg == "-pp" || arg == "--print-progress") {
        params.print_progress = true;
    } else if (arg == "-nt" || arg == "--no-timestamps") {
        params.no_timestamps = true;
    } else {
        return false;
    }
    return true;
#undef ARGV_NEXT
}

// #663: Whisper indexes the visible devices for both weights and execution.
// Filtering that list again here would renumber the selected GPU to zero.
static int parse_gpu_device(const char* value) {
    char* end = nullptr;
    errno = 0;
    const long index = std::strtol(value, &end, 10);
    if (errno == ERANGE || end == value || *end || index < 0 || index > INT_MAX) {
        fprintf(stderr, "crispasr: expected a nonnegative GPU device index, got '%s'\n", value);
        exit(2);
    }
    crispasr_pin_gpu_device((int)index);
    return (int)index;
}

static bool whisper_params_parse_arg_backend_vad(int argc, char** argv, int& i, whisper_params& params) {
    std::string arg = argv[i];
#define ARGV_NEXT (((i + 1) < argc) ? argv[++i] : requires_value_error(arg))

    if (arg == "-l" || arg == "--language") {
        params.language = whisper_param_turn_lowercase(ARGV_NEXT);
    } else if (arg == "-dl" || arg == "--detect-language") {
        params.detect_language = true;
    } else if (arg == "--lid-full-recording") {
        params.lid_full_recording = true;
    } else if (arg == "--prompt") {
        params.prompt = ARGV_NEXT;
    } else if (arg == "--ask") {
        params.ask = ARGV_NEXT;
    } else if (arg == "--carry-initial-prompt") {
        params.carry_initial_prompt = true;
    } else if (arg == "-m" || arg == "--model") {
        params.model = ARGV_NEXT;
        std::string auto_base;
        std::string auto_quant;
        if (params.model_quant.empty() && parse_auto_quant_spec(params.model, auto_base, auto_quant)) {
            params.model = auto_base;
            params.model_quant = auto_quant;
        }
    } else if (arg == "--model-quant") {
        params.model_quant = ARGV_NEXT;
    } else if (arg == "-oved" || arg == "--ov-e-device") {
        params.openvino_encode_device = ARGV_NEXT;
    } else if (arg == "-dtw" || arg == "--dtw") {
        params.dtw = ARGV_NEXT;
    } else if (arg == "-ls" || arg == "--log-score") {
        params.log_score = true;
    } else if (arg == "-dev" || arg == "--device") {
        params.gpu_device = parse_gpu_device(ARGV_NEXT);
    } else if (arg == "--gpu-backend") {
        params.gpu_backend = ARGV_NEXT;
        if (params.gpu_backend.size() == 4 && ci_starts_with(params.gpu_backend.c_str(), "auto"))
            params.gpu_backend.clear();
    } else if (arg == "--backend") {
        params.backend = ARGV_NEXT;
    } else if (arg == "-sl" || arg == "--source-lang") {
        params.source_lang = whisper_param_turn_lowercase(ARGV_NEXT);
    } else if (arg == "-tl" || arg == "--target-lang") {
        params.target_lang = whisper_param_turn_lowercase(ARGV_NEXT);
    } else if (arg == "--no-punctuation") {
        params.punctuation = false;
    } else if (arg == "--transcript-mode") {
        params.transcript_mode = ARGV_NEXT;
    } else if (arg == "--punc-model") {
        params.punc_model = ARGV_NEXT;
    } else if (arg == "--truecase-model") {
        params.truecase_model = ARGV_NEXT;
    } else if (arg == "--flush-after") {
        params.flush_after = std::stoi(ARGV_NEXT);
    } else if (arg == "-am" || arg == "--aligner-model") {
        params.aligner_model = ARGV_NEXT;
    } else if (arg == "--force-aligner" || arg == "-falign") {
        params.force_aligner = true;
    } else if (arg == "--no-auto-aligner") {
        params.no_auto_aligner = true;
    } else if (arg == "--ensemble-models") {
        params.ensemble_models = ARGV_NEXT;
    } else if (arg == "--ensemble-compare-json") {
        params.ensemble_compare_json = ARGV_NEXT;
    } else if (arg == "--ensemble-cascade") {
        params.ensemble_cascade = true;
    } else if (arg == "--ensemble-agree-threshold") {
        params.ensemble_agree_threshold = std::stod(ARGV_NEXT);
    } else if (arg == "--ensemble-pivot") {
        std::string v = ARGV_NEXT;
        if (v != "medoid" && v != "primary") {
            fprintf(stderr, "crispasr: --ensemble-pivot must be one of {medoid|primary} (got '%s')\n", v.c_str());
            return false;
        }
        params.ensemble_pivot = std::move(v);
    } else if (arg == "--ensemble-tokenizer") {
        std::string v = ARGV_NEXT;
        if (v != "auto" && v != "whitespace" && v != "char") {
            fprintf(stderr, "crispasr: --ensemble-tokenizer must be one of {auto|whitespace|char} (got '%s')\n",
                    v.c_str());
            return false;
        }
        params.ensemble_tokenizer = std::move(v);
    } else if (arg == "--ensemble-rescore") {
        params.ensemble_rescore = true;
    } else if (arg == "--ensemble-rescore-temp") {
        params.ensemble_rescore_temp = std::stod(ARGV_NEXT);
    } else if (arg == "--ensemble-ger-model") {
        params.ensemble_ger_model = ARGV_NEXT;
    } else if (arg == "--ensemble-ger-glossary") {
        params.ensemble_ger_glossary = ARGV_NEXT;
    } else if (arg == "--ensemble-reverse-model") {
        params.ensemble_reverse_model = ARGV_NEXT;
    } else if (arg == "--ensemble-reverse-weight") {
        params.ensemble_reverse_weight = std::stod(ARGV_NEXT);
    } else if (arg == "--denoise") {
        params.denoise = true;
    } else if (arg == "--denoise-mix") {
        params.denoise_mix = std::stof(ARGV_NEXT);
    } else if (arg == "--denoise-snr-gate") {
        params.denoise_snr_gate = std::stof(ARGV_NEXT);
    } else if (arg == "--strict-timed-export") {
        params.strict_timed_export = true;
    } else if (arg == "--timing-contract-json") {
        params.timing_contract_json = ARGV_NEXT;
    } else if (arg == "-n" || arg == "--max-new-tokens") {
        params.max_new_tokens = std::stoi(ARGV_NEXT);
        params.max_new_tokens_explicit = true;
    } else if (arg == "--frequency-penalty") {
        params.frequency_penalty = std::stof(ARGV_NEXT);
    } else if (arg == "-ck" || arg == "--chunk-seconds") {
        params.chunk_seconds = std::stoi(ARGV_NEXT);
        params.chunk_seconds_explicit = true;
    } else if (arg == "--chunk-overlap") {
        params.chunk_overlap_seconds = std::stof(ARGV_NEXT);
    } else if (arg == "--lcs-dedup") {
        std::string v = ARGV_NEXT;
        if (v != "auto" && v != "on" && v != "off") {
            fprintf(stderr, "crispasr: --lcs-dedup must be one of {auto|on|off} (got '%s')\n", v.c_str());
            return false;
        }
        params.lcs_dedup = std::move(v);
    } else if (arg == "--lcs-min-length") {
        const int v = std::stoi(ARGV_NEXT);
        if (v < 1) {
            fprintf(stderr, "crispasr: --lcs-min-length must be >= 1 (got %d)\n", v);
            return false;
        }
        params.lcs_min_length = v;
    } else if (arg == "--context") {
        params.context = ARGV_NEXT;
    } else if (arg == "--hotwords") {
        params.hotwords = ARGV_NEXT;
    } else if (arg == "--hotwords-file") {
        // Read one hotword per line from a file
        std::string path = ARGV_NEXT;
        FILE* f = fopen(path.c_str(), "r");
        if (f) {
            char line[1024];
            std::string acc;
            while (fgets(line, sizeof(line), f)) {
                std::string s(line);
                while (!s.empty() && (s.back() == '\n' || s.back() == '\r'))
                    s.pop_back();
                if (!s.empty()) {
                    if (!acc.empty())
                        acc += ",";
                    acc += s;
                }
            }
            fclose(f);
            params.hotwords = acc;
        } else {
            fprintf(stderr, "warning: cannot open hotwords file '%s'\n", path.c_str());
        }
    } else if (arg == "--prefix-text") {
        params.prefix_text = ARGV_NEXT;
    } else if (arg == "--hotwords-boost") {
        params.hotwords_boost = std::stof(ARGV_NEXT);
    } else if (arg == "--warmup") {
        params.warmup = true;
    } else if (arg == "--no-warmup") {
        params.no_warmup = true;
    } else if (arg == "--parakeet-decoder") {
        params.parakeet_decoder = ARGV_NEXT;
    } else if (arg == "--att-context") {
        // Issue #257: parakeet/canary local-attention window "L,R" (encoder
        // frames, 1 ≈ 80 ms) — NeMo change_attention_model. Bounds long-audio
        // encoder memory to O(T·window). "-1,-1" = full attention.
        const std::string v = ARGV_NEXT;
        int l = INT_MIN, r = INT_MIN;
        if (std::sscanf(v.c_str(), "%d,%d", &l, &r) == 2) {
            params.att_context_left = l;
            params.att_context_right = r;
        } else {
            fprintf(stderr, "crispasr: --att-context expects \"L,R\" (e.g. 128,128 or -1,-1), got '%s'\n", v.c_str());
        }
    } else if (arg == "--hikari-stride" || arg == "--hikari-refresh-stride") {
        params.hikari_refresh_stride = std::stoi(ARGV_NEXT);
    } else if (arg == "--lid-backend") {
        params.lid_backend = ARGV_NEXT;
    } else if (arg == "--lid-model") {
        params.lid_model = ARGV_NEXT;
    } else if (arg == "--lid-on-transcript") {
        params.lid_on_transcript = ARGV_NEXT;
    } else if (arg == "--diarize-method") {
        params.diarize_method = ARGV_NEXT;
    } else if (arg == "--diarize-model") {
        params.diarize_model = ARGV_NEXT;
    } else if (arg == "--sortformer-mode") {
        params.sortformer_mode = ARGV_NEXT;
    } else if (arg == "--sherpa-bin") {
        params.sherpa_bin = ARGV_NEXT;
    } else if (arg == "--sherpa-segment-model") {
        params.sherpa_segment_model = ARGV_NEXT;
    } else if (arg == "--sherpa-embedding-model") {
        params.sherpa_embedding_model = ARGV_NEXT;
    } else if (arg == "--sherpa-num-clusters") {
        params.sherpa_num_clusters = std::stoi(ARGV_NEXT);
    } else if (arg == "--speaker-db") {
        params.speaker_db = ARGV_NEXT;
    } else if (arg == "--enroll-speaker") {
        params.enroll_speaker = ARGV_NEXT;
    } else if (arg == "--titanet-model" || arg == "--spk-model") {
        params.titanet_model = ARGV_NEXT;
    } else if (arg == "--speaker-threshold" || arg == "-st") {
        params.speaker_threshold = std::stof(ARGV_NEXT);
    } else if (arg == "--expect-speakers") {
        // Closed roster (issue #266): the deployer asserts these enrolled,
        // consenting participants are present in the recording; matching
        // runs per global speaker cluster and ONLY against these names.
        // Required for --speaker-db matching — there is no open 1:N mode.
        params.expect_speakers = ARGV_NEXT;
    } else if (arg == "--diarize-embedder") {
        params.diarize_embedder = ARGV_NEXT;
    } else if (arg == "--diarize-speakers") {
        // Convenience opt-in for session-scoped speaker clustering: the
        // best out-of-box diarization that identifies no one. Enables
        // --diarize, the pyannote segmenter (proper speaker-turn
        // boundaries), and the default embedder so segments get
        // globally-stable per-recording "(speaker N)" labels. This is
        // purely transient diarization quality — embeddings are computed
        // per recording and discarded; nothing is persisted, no
        // voiceprint database, no names. (For named profiles see the
        // separate, deliberately opt-in --speaker-db / --enroll-speaker
        // biometric path documented in docs/diarization-speakers.md.)
        params.diarize = true;
        if (params.diarize_method.empty())
            params.diarize_method = "pyannote";
        if (params.diarize_embedder.empty())
            params.diarize_embedder = "auto";
    } else if (arg == "--speaker-db-consent") {
        // Affirms a lawful basis + explicit consent for the biometric
        // named-profile path. Without it, --enroll-speaker / --speaker-db
        // refuse to run (see crispasr_run.cpp). No-DB diarization
        // (--diarize-speakers / --diarize-embedder) never needs this.
        params.speaker_db_consent = true;
    } else if (arg == "--diarize-cluster-threshold") {
        params.diarize_cluster_threshold = std::stof(ARGV_NEXT);
        params.diarize_cluster_threshold_explicit = true;
    } else if (arg == "--diarize-max-speakers") {
        params.diarize_max_speakers = std::stoi(ARGV_NEXT);
        params.diarize_max_speakers_explicit = true;
    } else if (arg == "--diarize-num-speakers") {
        // >0 pins the speaker count for --diarize-method foxnose, skipping
        // automatic estimation entirely.
        params.diarize_num_speakers = std::stoi(ARGV_NEXT);
    } else if (arg == "--mtsidon-batch-speakers") {
        params.mtsidon_batch_speakers = true;
    } else if (arg == "--mtsidon-match-input-level" || arg == "--match-input-level") {
        params.mtsidon_match_input_level = true;
    } else if (arg == "--cache-dir") {
        params.cache_dir = ARGV_NEXT;
    } else if (arg == "--alt") {
        params.show_alternatives = true;
    } else if (arg == "--alt-n") {
        params.n_alternatives = std::stoi(ARGV_NEXT);
    } else if (arg == "--return-logits") {
        params.return_logits = true;
    } else if (arg == "--stream") {
        params.stream = true;
    } else if (arg == "--mic") {
        params.mic = true;
        params.stream = true;
    } else if (arg == "--live") {
        params.mic = true;
        params.stream = true;
        params.stream_continuous = true;
    } else if (arg == "--monitor") {
        params.stream_monitor = true;
    } else {
        return false;
    }
    return true;
#undef ARGV_NEXT
}

// TTS sampling controls shared with the server and Session API.
static bool whisper_params_parse_arg_tts_sampling(int argc, char** argv, int& i, whisper_params& params) {
    std::string arg = argv[i];
#define ARGV_NEXT (((i + 1) < argc) ? argv[++i] : requires_value_error(arg))
    // --top-k/--top-p are generic aliases (#564: moss-diarize reads the same fields).
    if (arg == "--tts-top-k" || arg == "--top-k") {
        params.tts_top_k = std::stoi(ARGV_NEXT);
    } else if (arg == "--tts-top-p" || arg == "--top-p") {
        params.tts_top_p = std::stof(ARGV_NEXT);
    } else if (arg == "--tts-repetition-penalty") {
        params.tts_repetition_penalty = std::stof(ARGV_NEXT);
    } else {
        return false;
    }
    return true;
#undef ARGV_NEXT
}

// Continuation of whisper_params_parse_arg_backend_vad — split off so the
// `else if` chain doesn't trip MSVC's C1061 "blocks nested too deeply"
// limit. MSVC parses `else if` as `else { if ... }`, so each branch adds
// +2 to the cumulative nesting depth tracked across the function; with
// 70+ branches the depth exceeds the 128-level limit. Two ~35-branch
// functions stay comfortably under it. The dispatch loop in
// `whisper_params_parse` calls both in sequence.
static bool whisper_params_parse_arg_streaming_tts(int argc, char** argv, int& i, whisper_params& params) {
    std::string arg = argv[i];
#define ARGV_NEXT (((i + 1) < argc) ? argv[++i] : requires_value_error(arg))

    if (arg == "--s2s") {
        params.s2s = true;
    } else if (arg == "--s2s-output") {
        params.s2s_output = ARGV_NEXT;
    } else if (arg == "--tts") {
        params.tts_text = ARGV_NEXT;
    } else if (arg == "--tts-output") {
        params.tts_output = ARGV_NEXT;
    } else if (arg == "--wav-format") {
        const std::string val = ARGV_NEXT;
        core_wav_fmt::WavSampleFormat parsed = core_wav_fmt::WavSampleFormat::Pcm16;
        if (!core_wav_fmt::parse_wav_format(val, parsed)) {
            fprintf(stderr, "error: invalid --wav-format '%s' (expected pcm16, pcm24, or f32)\n", val.c_str());
            return false;
        }
        params.wav_format = core_wav_fmt::wav_format_name(parsed);
    } else if (arg == "--tts-stream") {
        params.tts_stream = true;
    } else if (arg == "--voice") {
        params.tts_voice = ARGV_NEXT;
    } else if (arg == "--tts-steps") {
        params.tts_steps = std::stoi(ARGV_NEXT);
        if (params.tts_steps < 1)
            params.tts_steps = 1;
        if (params.tts_steps > 100)
            params.tts_steps = 100;
        // Also drive the native-knob path (f5 ode_steps, chatterbox cfm_steps),
        // which reads tts_num_steps; previously only vibevoice honoured this.
        params.tts_num_steps = params.tts_steps;
    } else if (arg == "--tts-min-speech-tokens") {
        // #360: the floor was reachable ONLY from /v1/audio/speech — no CLI
        // flag, no session ABI, no binding — while every other TTS knob has at
        // least the CLI. Units are the backend's AR decode step (MOSS: codec
        // frames at 12.5 Hz, so 80 ms each), not samples and not milliseconds.
        params.tts_min_speech_tokens = std::stoi(ARGV_NEXT);
        if (params.tts_min_speech_tokens < 0)
            params.tts_min_speech_tokens = 0;
    } else if (arg == "--tts-max-speech-tokens") {
        // The ceiling to that floor, in the same units. docs/tts.md named it before it existed.
        params.tts_max_speech_tokens = std::stoi(ARGV_NEXT);
        if (params.tts_max_speech_tokens < 0)
            params.tts_max_speech_tokens = -1;
    } else if (arg == "--tts-cfg-scale") {
        params.tts_cfg_scale = std::stof(ARGV_NEXT);
        if (params.tts_cfg_scale < 0.0f)
            params.tts_cfg_scale = 0.0f;
        if (params.tts_cfg_scale > 10.0f)
            params.tts_cfg_scale = 10.0f;
    } else if (arg == "--tts-speed") {
        params.tts_speed = std::stof(ARGV_NEXT);
        if (params.tts_speed <= 0.0f)
            params.tts_speed = 1.0f;
        if (params.tts_speed > 4.0f)
            params.tts_speed = 4.0f;
    } else if (arg == "--tts-pitch-shift") {
        params.tts_pitch_shift = std::stof(ARGV_NEXT);
    } else if (arg == "--tts-duration") {
        // Exact target duration in seconds (omnivoice; upstream `duration` parity).
        params.tts_duration = std::stof(ARGV_NEXT);
        if (params.tts_duration < 0.0f)
            params.tts_duration = 0.0f;
        if (params.tts_duration > 600.0f)
            params.tts_duration = 600.0f;
    } else if (arg == "--codec-model") {
        params.tts_codec_model = ARGV_NEXT;
        std::string auto_base;
        std::string auto_quant;
        if (params.tts_codec_quant.empty() && parse_auto_quant_spec(params.tts_codec_model, auto_base, auto_quant)) {
            params.tts_codec_model = auto_base;
            params.tts_codec_quant = auto_quant;
        }
    } else if (arg == "--codec-quant") {
        params.tts_codec_quant = ARGV_NEXT;
    } else if (arg == "--ref-text") {
        params.tts_ref_text = ARGV_NEXT;
    } else if (arg == "--ref-asr") {
        params.tts_ref_asr = ARGV_NEXT;
    } else if (arg == "--make-ref") {
        params.make_ref = true;
    } else if (arg == "--make-ref-output") {
        params.make_ref_output = ARGV_NEXT;
    } else if (arg == "--make-ref-aligner") {
        params.make_ref_aligner = ARGV_NEXT;
    } else if (arg == "--make-ref-encoder") {
        params.make_ref_encoder = ARGV_NEXT;
    } else if (arg == "--align") {
        params.align = true;
    } else if (arg == "--align-output") {
        params.align_output = ARGV_NEXT;
    } else if (arg == "--align-format") {
        params.align_format = ARGV_NEXT;
    } else if (arg == "--align-only") {
        params.align_only = true;
    } else if (arg == "--ultra-head") {
        params.ultra_head = ARGV_NEXT;
    } else if (arg == "--align-granularity") {
        params.align_granularity = ARGV_NEXT;
    } else if (arg == "--text-file") {
        params.text_file = ARGV_NEXT;
    } else if (arg == "--instruct" || arg == "--tts-instruct") {
        params.tts_instruct = ARGV_NEXT;
    } else if (arg == "--tts-phonemes") {
        params.tts_phonemes = ARGV_NEXT;
    } else if (arg == "--voice-dir") {
        params.tts_voice_dir = ARGV_NEXT;
    } else if (arg == "--tts-max-input-chars") {
        params.tts_max_input_chars = std::stoi(ARGV_NEXT);
    } else if (arg == "--watermark-model") {
        params.watermark_model = ARGV_NEXT;
    } else if (arg == "--detect-watermark") {
        params.detect_watermark_file = ARGV_NEXT;
    } else if (arg == "--print-speaker-identity") {
        // Whose voice does this file produce? Prints real_person / synthetic /
        // unknown and exits — the same answer the disclosure gate uses.
        params.print_speaker_identity_file = ARGV_NEXT;
    } else if (arg == "--c2pa-cert") {
        params.c2pa_cert = ARGV_NEXT;
    } else if (arg == "--c2pa-key") {
        params.c2pa_key = ARGV_NEXT;
    } else if (arg == "--consent-log") {
        params.consent_log = ARGV_NEXT;
        crispasr_consent::set_log_path(params.consent_log);
    } else if (arg == "--i-have-rights") {
        // Voice-cloning consent attestation. Required when --voice points
        // to a .wav reference file (i.e. voice cloning). By passing this
        // flag the user attests: "I have the consent of the speaker whose
        // voice this clones, or it is my own voice."
        params.tts_voice_clone_consent = true;
        params.tts_consent_attestation = "CLI --i-have-rights flag";
    } else if (arg == "--speaker-identity") {
        // Whose voice a PRESET voice is: real_person | synthetic | unknown.
        // Answers the Art. 50(4) question the model card usually leaves open;
        // validated at use so a typo can't silently weaken the duty.
        params.tts_speaker_identity = ARGV_NEXT;
    } else if (arg == "--no-spoken-disclaimer") {
        params.tts_no_spoken_disclaimer = true;
    } else if (arg == "--no-watermark") {
        params.tts_no_watermark = true;
    } else if (arg == "--accept-marking-responsibility") {
        // Explicit attestation required to honor any provenance opt-out
        // (--no-watermark / --no-spoken-disclaimer / --no-c2pa). By passing this
        // the operator affirms AI-content marking/disclosure responsibility is theirs.
        params.tts_marking_responsibility_accepted = true;
        if (params.tts_marking_attestation.empty())
            params.tts_marking_attestation = "CLI --accept-marking-responsibility flag";
    } else if (arg == "--no-c2pa") {
        params.tts_no_c2pa = true;
    } else if (arg == "--cors-origin") {
        params.server_cors_origin = ARGV_NEXT;
    } else if (arg == "--chat-model") {
        // Optional GGUF chat model — enables POST /v1/chat/completions
        // on the server. Independent of the primary --model so a
        // server can host ASR + chat off two different GGUFs.
        params.chat_model = ARGV_NEXT;
    } else if (arg == "--chat-ctx") {
        params.chat_n_ctx = std::stoi(ARGV_NEXT);
    } else if (arg == "--chat-gpu-layers") {
        params.chat_n_gpu_layers = std::stoi(ARGV_NEXT);
    } else if (arg == "--separate-model") {
        params.separate_model = ARGV_NEXT;
    } else if (arg == "--g2p-dict") {
        params.g2p_dict = ARGV_NEXT;
    } else if (arg == "--tts-trim-silence") {
        params.tts_trim_silence = true;
    } else if (arg == "--tts-pad-silence-ms") {
        params.tts_pad_silence_ms = std::stoi(ARGV_NEXT);
    } else if (arg == "--tts-play") {
        params.tts_play = true;
    } else if (arg == "--tts-play-device") {
        params.tts_play_device = std::stoi(ARGV_NEXT);
    } else if (arg == "--text") {
        params.text_input = ARGV_NEXT;
    } else if (arg == "--accept-license") {
        if (++i >= argc) {
            fprintf(stderr, "error: --accept-license requires an SPDX tag (or \"all\")\n");
            return false;
        }
        params.accept_license = argv[i];
        // Publish via the env var the library already consults rather than
        // calling into crispasr-lib: cli.cpp links ahead of it (see the
        // left-to-right static-link note in examples/cli/CMakeLists.txt), and
        // this reaches every resolve path — CLI, session C-ABI, server —
        // without threading a parameter through 46 call sites.
        setenv("CRISPASR_ACCEPT_LICENSE", params.accept_license.c_str(), /*overwrite=*/1);
    } else if (arg == "--auto-download") {
        params.auto_download = true;
    } else if (arg == "--hf-repo" || arg == "-hfr") {
        // Issue #128 — llama-server-compatible convenience. Accept
        // either "OWNER/REPO" alone or "OWNER/REPO:FILE" shorthand.
        std::string raw = ARGV_NEXT;
        auto colon = raw.find(':');
        if (colon != std::string::npos) {
            params.hf_repo = raw.substr(0, colon);
            params.hf_file = raw.substr(colon + 1);
        } else {
            params.hf_repo = raw;
        }
        params.auto_download = true; // --hf-repo implies auto-download
    } else if (arg == "--hf-file" || arg == "-hff") {
        params.hf_file = ARGV_NEXT;
        params.auto_download = true;
    } else {
        return false;
    }
    return true;
#undef ARGV_NEXT
}

// Second half of the above, split for the same MSVC C1061 nesting limit.
static bool whisper_params_parse_arg_streaming_tts2(int argc, char** argv, int& i, whisper_params& params) {
    std::string arg = argv[i];
#define ARGV_NEXT (((i + 1) < argc) ? argv[++i] : requires_value_error(arg))
    if (arg == "--dry-run-resolve") {
        params.dry_run_resolve = true;
    } else if (arg == "--tts-verify") {
        params.tts_verify = true;
    } else if (arg == "--tts-verify-attempts") {
        params.tts_verify_attempts = std::max(1, std::min(10, std::stoi(ARGV_NEXT)));
    } else if (arg == "--tts-verify-asr") {
        params.tts_verify_asr = ARGV_NEXT;
    } else if (arg == "--tts-verify-max-wer") {
        params.tts_verify_max_wer = std::max(0.0, std::min(1.0, std::stod(ARGV_NEXT)));
    } else if (arg == "--tts-crossfade-ms") {
        params.tts_crossfade_ms = std::max(0, std::min(500, std::stoi(ARGV_NEXT)));
    } else if (arg == "--tts-normalize-loudness") {
        params.tts_normalize_loudness = true;
    } else if (arg == "--dry-run-ignore-cache") {
        params.dry_run_ignore_cache = true;
    } else if (arg == "--server") {
        params.server = true;
    } else if (arg == "--host") {
        params.server_host = ARGV_NEXT;
    } else if (arg == "--port") {
        params.server_port = std::stoi(ARGV_NEXT);
    } else if (arg == "--ws-port") {
        params.server_ws_port = std::stoi(ARGV_NEXT);
    } else if (arg == "--wyoming-port") {
        params.wyoming_port = std::stoi(ARGV_NEXT);
    } else if (arg == "--server-workers") {
        params.server_workers = std::max(1, std::stoi(ARGV_NEXT));
    } else if (arg == "--api-keys") {
        params.server_api_keys = ARGV_NEXT;
    } else if (arg == "--stream-step") {
        params.stream_step_ms = std::stoi(ARGV_NEXT);
        params.stream_step_explicit = true;
    } else if (arg == "--stream-length") {
        params.stream_length_ms = std::stoi(ARGV_NEXT);
        params.stream_length_explicit = true;
    } else if (arg == "--stream-realtime") {
        params.stream_realtime = true;
    } else if (arg == "--stream-session") {
        params.stream_session = true;
    } else if (arg == "--stream-keep") {
        params.stream_keep_ms = std::stoi(ARGV_NEXT);
    } else if (arg == "--stream-json") {
        // Issue #84: machine-readable JSON-Lines streaming events.
        params.stream_json = true;
    } else if (arg == "--stream-final-on-silence-ms") {
        params.stream_final_silence_ms = std::stoi(ARGV_NEXT);
    } else if (arg == "--stream-vad-merge-gap-ms") {
        params.stream_vad_merge_gap_ms = std::stoi(ARGV_NEXT);
        if (params.stream_vad_merge_gap_ms < 0) {
            fprintf(stderr, "crispasr: --stream-vad-merge-gap-ms must be >= 0\n");
            exit(2);
        }
    } else if (arg == "--stream-partial-decode-ms") {
        params.stream_partial_decode_ms = std::stoi(ARGV_NEXT);
        if (params.stream_partial_decode_ms < 0) {
            fprintf(stderr, "crispasr: --stream-partial-decode-ms must be >= 0\n");
            exit(2);
        }
    } else if (arg == "--stream-partial-tail-sec") {
        params.stream_partial_tail_sec = std::stoi(ARGV_NEXT);
        if (params.stream_partial_tail_sec < 0) {
            fprintf(stderr, "crispasr: --stream-partial-tail-sec must be >= 0\n");
            exit(2);
        }
    } else if (arg == "--stream-punc") {
        std::string mode = ARGV_NEXT;
        if (!crispasr_stream_punc_mode_valid(mode)) {
            fprintf(stderr, "crispasr: --stream-punc must be 'off', 'final', or 'partial' (got '%s')\n", mode.c_str());
            exit(2);
        }
        params.stream_punc = mode;
    } else if (arg == "--stream-final-mode") {
        std::string mode = ARGV_NEXT;
        if (mode != "redecode" && mode != "prefix") {
            fprintf(stderr, "crispasr: --stream-final-mode must be 'redecode' or 'prefix' (got '%s')\n", mode.c_str());
            exit(2);
        }
        params.stream_final_mode = mode;
    } else if (arg == "--stream-utterance-max-sec") {
        params.stream_utterance_max_sec = std::stoi(ARGV_NEXT);
    } else if (arg == "--firered-vad-debug") {
        // Issue #84: opt-in debug dump from src/firered_vad.cpp.
        // Plumbed via env var so src/ doesn't have to learn about
        // whisper_params; firered_vad reads the env on each call.
        params.firered_vad_debug = true;
#ifdef _WIN32
        _putenv_s("CRISPASR_FIRERED_VAD_DEBUG", "1");
#else
        setenv("CRISPASR_FIRERED_VAD_DEBUG", "1", 1);
#endif
    } else if (arg == "--list-backends") {
        crispasr_print_backend_matrix();
        exit(0);
    } else if (arg == "--list-backends-json") {
        crispasr_print_backend_matrix_json();
        exit(0);
    } else if (arg == "--suitability-json") {
        CrispasrSuitabilityRequest req;
        req.cache_dir_override = params.cache_dir;
        req.accepted_license = params.accept_license;
        const std::string out = params.backend.empty()
                                    ? crispasr_suitability_all_json(req.cache_dir_override, req.accepted_license)
                                    : crispasr_suitability_one_json(params.backend, req);
        printf("%s\n", out.c_str());
        exit(0);
    } else if (arg == "--vad") {
        params.vad = true;
    } else if (arg == "-vm" || arg == "--vad-model") {
        params.vad_model = ARGV_NEXT;
    } else if (arg == "-vt" || arg == "--vad-threshold") {
        params.vad_threshold = std::stof(ARGV_NEXT);
        // Issue #83 follow-up: mark explicit so per-model auto-tuning
        // (whisper-vad-encdec lowers default to 0.30) doesn't override.
        params.vad_threshold_explicit = true;
    } else if (arg == "-vspd" || arg == "--vad-min-speech-duration-ms") {
        params.vad_min_speech_duration_ms = std::stoi(ARGV_NEXT);
    } else if (arg == "-vsd" || arg == "--vad-min-silence-duration-ms") {
        params.vad_min_silence_duration_ms = std::stoi(ARGV_NEXT);
    } else if (arg == "-vmsd" || arg == "--vad-max-speech-duration-s") {
        params.vad_max_speech_duration_s = std::stof(ARGV_NEXT);
    } else if (arg == "-vp" || arg == "--vad-speech-pad-ms") {
        params.vad_speech_pad_ms = std::stoi(ARGV_NEXT);
    } else if (arg == "-vo" || arg == "--vad-samples-overlap") {
        params.vad_samples_overlap = std::stof(ARGV_NEXT);
    } else if (arg == "--vad-stitch") {
        params.vad_stitch = true;
    } else if (arg == "--vad-export") {
        params.vad_export_file = ARGV_NEXT;
        params.vad = true; // #227: export implies VAD
    } else if (arg == "--vad-import") {
        params.vad_import_file = ARGV_NEXT;
        params.vad = true; // #227: import implies VAD
    } else if (arg == "--vad-import-strict") {
        params.vad_import_strict = true; // #227: refuse a chunk-length mismatch
    } else if (arg == "--strict-pipeline") {
        params.strict_pipeline = true; // #311: require every explicitly-requested aux stage to succeed
    } else if (arg == "--require-vad") {
        params.require_vad = true; // #311
    } else if (arg == "--require-word-timestamps") {
        params.require_word_timestamps = true; // #311
    } else if (arg == "--require-punctuation") {
        params.require_punctuation = true; // #311
    } else if (arg == "--vad-export-raw") {
        params.vad_export_file = ARGV_NEXT;
        params.vad_export_raw = true; // #227: export raw speech segments, not chunks
        params.vad = true;
    } else if (arg == "--separate") {
        params.separate = true; // §248 source separation task
    } else if (arg == "--stems") {
        params.stems = ARGV_NEXT;
    } else if (arg == "--sep-output-dir") {
        params.sep_output_dir = ARGV_NEXT;
    } else if (arg == "--beats") {
        params.beats = true; // beat / downbeat tracking task — beat-this
    } else if (arg == "--beats-format") {
        params.beats_format = ARGV_NEXT;
    } else if (arg == "--piano") {
        params.piano = true; // piano transcription task — note events out
    } else if (arg == "--piano-format") {
        params.piano_format = ARGV_NEXT;
    } else if (arg == "--tab") {
        params.tab = true; // guitar tablature task — tabcnn
    } else if (arg == "--tab-format") {
        params.tab_format = ARGV_NEXT;
    } else if (arg == "--chords") {
        params.chords = true; // chord recognition task — btc
    } else if (arg == "--chords-format") {
        params.chords_format = ARGV_NEXT;
    } else if (arg == "--turns") {
        params.turns = true; // turn-taking for voice agents (#764)
    } else if (arg == "--turns-format") {
        params.turns_format = ARGV_NEXT;
    } else if (arg == "--turns-set") {
        params.turns_options.push_back(ARGV_NEXT);
    } else if (arg == "--pitch") {
        params.pitch = true; // pitch (F0) task — crepe
    } else if (arg == "--pitch-format") {
        params.pitch_format = ARGV_NEXT;
    } else if (arg == "--pitch-hop-ms") {
        params.pitch_hop_ms = std::stof(ARGV_NEXT);
    } else {
        return false;
    }
    return true;
#undef ARGV_NEXT
}

// Live and text translation flags — their own chunk for the same MSVC C1061
// reason as the split below: whisper_params_parse_arg_streaming_tts had
// grown to 124 branches and broke the Windows build.
static bool whisper_params_parse_arg_translate(int argc, char** argv, int& i, whisper_params& params) {
    std::string arg = argv[i];
#define ARGV_NEXT (((i + 1) < argc) ? argv[++i] : requires_value_error(arg))
    if (arg == "--translate-max-tokens") {
        params.translate_max_tokens = std::stoi(ARGV_NEXT);
    } else if (arg == "-trsl" || arg == "--tr-sl" || arg == "--translate-source-lang") {
        params.translate_source_lang = whisper_param_turn_lowercase(ARGV_NEXT);
    } else if (arg == "-trtl" || arg == "--tr-tl" || arg == "--translate-target-lang") {
        params.translate_target_lang = whisper_param_turn_lowercase(ARGV_NEXT);
    } else if (arg == "--live-translate") {
        // Preset: microphone in, transcript + translation out. The stream
        // defaults it implies are applied in crispasr_run.cpp.
        params.live_translate = true;
        params.mic = true;
        params.stream = true;
    } else if (arg == "--translate-model") {
        params.translate_model = ARGV_NEXT;
    } else if (arg == "--translate-backend") {
        params.translate_backend = ARGV_NEXT;
    } else if (arg == "--translate-prompt") {
        params.translate_prompt = ARGV_NEXT;
    } else if (arg == "--translate-context") {
        params.translate_context = ARGV_NEXT;
    } else if (arg == "--translate-glossary") {
        params.translate_glossary = ARGV_NEXT;
    } else if (arg == "--translate-style") {
        params.translate_style = whisper_param_turn_lowercase(ARGV_NEXT);
        if (params.translate_style != "plain" && params.translate_style != "polite") {
            fprintf(stderr, "crispasr: --translate-style must be plain or polite\n");
            exit(2);
        }
    } else if (arg == "--translate-history") {
        params.translate_history = std::stoi(ARGV_NEXT);
        if (params.translate_history < 0) {
            fprintf(stderr, "crispasr: --translate-history must be >= 0\n");
            exit(2);
        }
    } else if (arg == "--translate-revise") {
        params.translate_revise_model = ARGV_NEXT;
    } else if (arg == "--translate-revise-asr") {
        params.translate_revise_asr = ARGV_NEXT;
    } else if (arg == "--translate-view") {
        params.translate_view = ARGV_NEXT;
    } else if (arg == "--translate-revise-backlog") {
        params.translate_revise_backlog = std::stoi(ARGV_NEXT);
    } else if (arg == "--translate-beam") {
        params.translate_beam = std::stoi(ARGV_NEXT);
        if (params.translate_beam < 0) {
            fprintf(stderr, "crispasr: --translate-beam must be >= 0\n");
            exit(2);
        }
    } else if (arg == "--translate-batch") {
        params.translate_batch = std::stoi(ARGV_NEXT);
        if (params.translate_batch < 1 || params.translate_batch > 64) {
            fprintf(stderr, "crispasr: --translate-batch must be 1-64\n");
            exit(2);
        }
    } else if (arg == "--no-translate-drafts") {
        params.translate_drafts = false;
    } else {
        return false;
    }
    return true;
#undef ARGV_NEXT
}

static bool whisper_params_parse(int argc, char** argv, whisper_params& params) {
    if (const char* env_device = std::getenv("CRISPASR_ARG_DEVICE")) {
        params.gpu_device = parse_gpu_device(env_device);
    }

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "-") {
            params.fname_inp.push_back(arg);
            continue;
        }

        if (arg[0] != '-') {
            params.fname_inp.push_back(arg);
            continue;
        }

        if (arg == "-h" || arg == "--help") {
            // Explicitly requested help is the program's OUTPUT: it goes to
            // stdout and exits 0, so `crispasr --help | less` works (#420).
            // Usage printed because of a usage ERROR goes to stderr with a
            // non-zero status instead — see the call sites below.
            whisper_print_usage(argc, argv, params, stdout);
            exit(0);
        }

        if (arg == "--version") {
            crispasr_print_build_info(stdout);
            exit(0);
        }

        if (arg == "--diagnostics" || arg == "--diag") {
            crispasr_print_full_diagnostics(stderr);
            exit(0);
        }

        if (whisper_params_parse_arg_general(argc, argv, i, params)) {
            continue;
        }
        if (whisper_params_parse_arg_output(argc, argv, i, params)) {
            continue;
        }
        if (whisper_params_parse_arg_backend_vad(argc, argv, i, params)) {
            continue;
        }
        if (whisper_params_parse_arg_tts_sampling(argc, argv, i, params)) {
            continue;
        }
        if (whisper_params_parse_arg_streaming_tts(argc, argv, i, params)) {
            continue;
        }
        if (whisper_params_parse_arg_translate(argc, argv, i, params)) {
            continue;
        }
        if (whisper_params_parse_arg_streaming_tts2(argc, argv, i, params)) {
            continue;
        }

        fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
        whisper_print_usage(argc, argv, params, stderr);
        exit(1);
    }

    return true;
}

static void whisper_print_usage(int /*argc*/, char** argv, const whisper_params& params, FILE* out) {
    fprintf(out, "\n");
    fprintf(out, "usage: %s [options] file0 file1 ...\n", argv[0]);
    fprintf(out, "supported audio formats: wav, mp3, flac, ogg (native); m4a, aac, opus, webm, wma (via ffmpeg)\n");
    fprintf(out, "\n");
    fprintf(out, "options:\n");
    fprintf(out, "  -h,        --help                 [default] show this help message and exit\n");
    fprintf(out, "             --version              print build info (version, git SHA, backends) and exit\n");
    fprintf(out, "             --diagnostics          full diagnostics (build + env + GPU enumeration) and exit\n");
    fprintf(out, "  -t N,      --threads N            [%-7d] number of threads to use during computation\n",
            params.n_threads);
    fprintf(out, "  -p N,      --processors N         [%-7d] number of processors to use during computation\n",
            params.n_processors);
    fprintf(out, "  -ot N,     --offset-t N           [%-7d] time offset in milliseconds\n", params.offset_t_ms);
    fprintf(out, "  -on N,     --offset-n N           [%-7d] segment index offset\n", params.offset_n);
    fprintf(out, "  -d  N,     --duration N           [%-7d] duration of audio to process in milliseconds\n",
            params.duration_ms);
    fprintf(out, "  -mc N,     --max-context N        [%-7d] maximum number of text context tokens to store\n",
            params.max_context);
    fprintf(out, "  -sp,       --split-on-punct       [%-7s] split subtitle lines at sentence-ending punctuation\n",
            params.split_on_punct ? "true" : "false");
    fprintf(out,
            "             --no-split-cjk         no CJK subtitle rules with -sp (clause, 42-character, 8 s breaks)\n");
    fprintf(out, "             --no-cjk-length-split  CJK rules without the implicit 42-character target\n");
    fprintf(out, "  -ml N,     --max-len N            [%-7d] maximum segment length in characters\n", params.max_len);
    fprintf(out,
            "             --hotwords LIST       [%-7s] comma-separated keyword list to bias recognition "
            "(granite: KWB prompt)\n",
            params.hotwords.empty() ? "" : params.hotwords.c_str());
    fprintf(out,
            "             --context TEXT        [%-7s] hotword/context text injected into the prompt "
            "(qwen3, vibevoice-asr)\n",
            params.context.empty() ? "" : "set");
    fprintf(out,
            "             --prefix-text TEXT    [%-7s] granite incremental decoding: seed the transcript so "
            "the model continues from it\n",
            params.prefix_text.empty() ? "" : "set");
    fprintf(out, "  -sow,      --split-on-word        [%-7s] split on word rather than on token\n",
            params.split_on_word ? "true" : "false");
    fprintf(out, "  -bo N,     --best-of N            [%-7d] number of best candidates to keep\n", params.best_of);
    fprintf(out, "  -bs N,     --beam-size N          [%-7s] beam size (default: greedy, -bs 5 for beam search)\n",
            params.beam_size > 0 ? std::to_string(params.beam_size).c_str() : "greedy");
    fprintf(out, "  -ac N,     --audio-ctx N          [%-7d] audio context size (0 - all)\n", params.audio_ctx);
    fprintf(out, "  -wt N,     --word-thold N         [%-7.2f] word timestamp probability threshold\n",
            params.word_thold);
    fprintf(out, "  -et N,     --entropy-thold N      [%-7.2f] entropy threshold for decoder fail\n",
            params.entropy_thold);
    fprintf(out, "  -lpt N,    --logprob-thold N      [%-7.2f] log probability threshold for decoder fail\n",
            params.logprob_thold);
    fprintf(out, "  -nth N,    --no-speech-thold N    [%-7.2f] no speech threshold\n", params.no_speech_thold);
    fprintf(out, "             --sensitivity S       [%-7s] preset for the four thresholds above: %s\n", "balanced",
            core_sensitivity::preset_list());
    fprintf(out, "  -tp,       --temperature N        [%-7.2f] The sampling temperature, between 0 and 1\n",
            params.temperature);
    fprintf(out, "             --seed N               [%-7d] RNG seed for sampling (0 = non-deterministic)\n",
            (int)params.seed);
    fprintf(out, "  -tpi,      --temperature-inc N    [%-7.2f] The increment of temperature, between 0 and 1\n",
            params.temperature_inc);
    fprintf(out, "  -debug,    --debug-mode           [%-7s] enable debug mode (eg. dump log_mel)\n",
            params.debug_mode ? "true" : "false");
    fprintf(out, "  -tr,       --translate            [%-7s] translate from source language to english\n",
            params.translate ? "true" : "false");
    fprintf(out, "  -di,       --diarize              [%-7s] stereo audio diarization\n",
            params.diarize ? "true" : "false");
    fprintf(out,
            "            --no-speaker-labels    [%-7s] diarize, but keep \"(speaker N)\" out of txt/srt/vtt/lrc text "
            "(JSON keeps it)\n",
            params.no_speaker_labels ? "true" : "false");
    fprintf(out, "  -tdrz,     --tinydiarize          [%-7s] enable tinydiarize (requires a tdrz model)\n",
            params.tinydiarize ? "true" : "false");
    fprintf(out, "  -nf,       --no-fallback          [%-7s] do not use temperature fallback while decoding\n",
            params.no_fallback ? "true" : "false");
    fprintf(out, "  -otxt,     --output-txt           [%-7s] output result in a text file\n",
            params.output_txt ? "true" : "false");
    fprintf(out, "  -ovtt,     --output-vtt           [%-7s] output result in a vtt file\n",
            params.output_vtt ? "true" : "false");
    fprintf(out, "  -osrt,     --output-srt           [%-7s] output result in a srt file\n",
            params.output_srt ? "true" : "false");
    fprintf(out, "  -olrc,     --output-lrc           [%-7s] output result in a lrc file\n",
            params.output_lrc ? "true" : "false");
    fprintf(out, "  -owts,     --output-words         [%-7s] output script for generating karaoke video\n",
            params.output_wts ? "true" : "false");
    fprintf(out, "  -fp,       --font-path            [%-7s] path to a monospace font for karaoke video\n",
            params.font_path.c_str());
    fprintf(out, "  -ocsv,     --output-csv           [%-7s] output result in a CSV file\n",
            params.output_csv ? "true" : "false");
    fprintf(out, "  -oj,       --output-json          [%-7s] output result in a JSON file\n",
            params.output_jsn ? "true" : "false");
    fprintf(out, "  -ojf,      --output-json-full     [%-7s] include more information in the JSON file\n",
            params.output_jsn_full ? "true" : "false");
    fprintf(out, "  -of FNAME, --output-file FNAME    [%-7s] output file path (without file extension)\n", "");
    fprintf(out, "  -np,       --no-prints            [%-7s] do not print anything other than the results\n",
            params.no_prints ? "true" : "false");
    fprintf(
        out,
        "  -v,        --verbose              [%-7s] verbose debug: model/cache paths, device pick, per-stage timings\n",
        params.verbose ? "true" : "false");
    fprintf(out, "  -ps,       --print-special        [%-7s] print special tokens\n",
            params.print_special ? "true" : "false");
    fprintf(out, "  -pc,       --print-colors         [%-7s] print colors\n", params.print_colors ? "true" : "false");
    fprintf(out,
            "             --print-confidence     [%-7s] print per-token confidence (word[NN%%]) after the transcript\n",
            params.print_confidence ? "true" : "false");
    fprintf(out, "  -pp,       --print-progress       [%-7s] print progress\n",
            params.print_progress ? "true" : "false");
    fprintf(out, "  -nt,       --no-timestamps        [%-7s] do not print timestamps\n",
            params.no_timestamps ? "true" : "false");
    fprintf(out, "  -l LANG,   --language LANG        [%-7s] spoken language ('auto' for auto-detect)\n",
            params.language.c_str());
    fprintf(out, "  -dl,       --detect-language      [%-7s] exit after automatically detecting language\n",
            params.detect_language ? "true" : "false");
    fprintf(out, "             --prompt PROMPT        [%-7s] initial prompt (max n_text_ctx/2 tokens)\n",
            params.prompt.c_str());
    fprintf(out, "             --carry-initial-prompt [%-7s] always prepend initial prompt\n",
            params.carry_initial_prompt ? "true" : "false");
    fprintf(out, "  -m FNAME,  --model FNAME          [%-7s] model path\n", params.model.c_str());
    fprintf(out, "             --model-quant Q        [%-7s] preferred quant for registry / auto model resolution\n",
            params.model_quant.c_str());
    fprintf(out, "  -f FNAME,  --file FNAME           [%-7s] input audio file path\n", "");
    fprintf(out, "  -oved D,   --ov-e-device DNAME    [%-7s] the OpenVINO device used for encode inference\n",
            params.openvino_encode_device.c_str());
    fprintf(out, "  -dtw MODEL --dtw MODEL            [%-7s] compute token-level timestamps\n", params.dtw.c_str());
    fprintf(out, "  -ls,       --log-score            [%-7s] log best decoder scores of tokens\n",
            params.log_score ? "true" : "false");
    fprintf(out, "  -ng,       --no-gpu               [%-7s] disable GPU\n", params.use_gpu ? "false" : "true");
    fprintf(out, "  -dev N,    --device N             [%-7d] visible GPU index within the selected backend\n",
            params.gpu_device);
    fprintf(
        out,
        "  --gpu-backend NAME                [%-7s] force GPU backend: cuda|vulkan|metal|cann|cpu (default: auto)\n",
        params.gpu_backend.empty() ? "auto" : params.gpu_backend.c_str());
    fprintf(out, "  -fa,       --flash-attn           [%-7s] enable flash attention\n",
            params.flash_attn ? "true" : "false");
    fprintf(out, "  -nfa,      --no-flash-attn        [%-7s] disable flash attention\n",
            params.flash_attn ? "false" : "true");
    fprintf(out, "  -sns,      --suppress-nst         [%-7s] suppress non-speech tokens\n",
            params.suppress_nst ? "true" : "false");
    fprintf(out, "  --suppress-regex REGEX            [%-7s] regular expression matching tokens to suppress\n",
            params.suppress_regex.c_str());
    fprintf(out, "  --grammar GRAMMAR                 [%-7s] GBNF grammar to guide decoding\n", params.grammar.c_str());
    fprintf(out, "  --grammar-rule RULE               [%-7s] top-level GBNF grammar rule name\n",
            params.grammar_rule.c_str());
    fprintf(out, "  --grammar-penalty N               [%-7.1f] scales down logits of nongrammar tokens\n",
            params.grammar_penalty);
    fprintf(out, "  --grammar-strict                  [%-7s] no end-of-text until the grammar is complete\n",
            params.grammar_strict ? "true" : "false");
    // crispasr backend dispatch
    fprintf(out, "\ncrispasr backend options (select a non-whisper model):\n");
    fprintf(out,
            "  --backend NAME                    [%-7s] force a backend, e.g. cohere (Transcribe 03-2026) "
            "or cohere_v2 (Transcribe 2 / Nano). See --list-backends\n",
            params.backend.c_str());
    fprintf(out, "  --list-backends                   list backends compiled into this binary and exit\n");
    fprintf(out, "  --list-backends-json              same as --list-backends but JSON-formatted, for tooling\n");
    fprintf(out,
            "  --suitability-json                versioned suitability/readiness contract (crispasr.suitability.v1)\n");
    fprintf(out, "  -sl LANG,  --source-lang LANG     [%-7s] source language (canary AST; TTS: the\n",
            params.source_lang.c_str());
    fprintf(out, "                                              language a --voice clone reference is spoken in)\n");
    fprintf(out, "  -tl LANG,  --target-lang LANG     [%-7s] target language (canary AST; TTS: the\n",
            params.target_lang.c_str());
    fprintf(out, "                                              language to speak, overrides -l)\n");
    fprintf(out, "             --no-punctuation       [%-7s] disable punctuation (canary, cohere)\n",
            params.punctuation ? "false" : "true");
    fprintf(out, "             --transcript-mode MODE [%-7s] cohere_v2: verbatim (keeps fillers) or clean\n",
            params.transcript_mode.empty() ? "verbatim" : params.transcript_mode.c_str());
    fprintf(out, "             --punc-model FNAME     [%-7s] punctuation GGUF: auto|firered|fullstop|punctuate-all\n",
            params.punc_model.c_str());
    fprintf(out, "             --truecase-model FNAME [%-7s] truecaser: auto (de) or path to .bin\n",
            params.truecase_model.c_str());
    fprintf(out, "             --flush-after N        [%-7d] flush SRT to stdout every N segments (0=all at end)\n",
            params.flush_after);
    fprintf(out, "  -am FNAME, --aligner-model FNAME  [%-7s] CTC aligner GGUF (LLM backends word timestamps)\n",
            params.aligner_model.c_str());
    fprintf(out,
            "  -falign,   --force-aligner        [%-7s] use the CTC aligner's word "
            "timestamps even when the backend produces native ones (issue #62)\n",
            params.force_aligner ? "true" : "false");
    fprintf(out,
            "             --no-auto-aligner      [%-7s] for --backend canary, skip the implicit "
            "`-am auto --force-aligner` default (SubtitleEdit #10775)\n",
            params.no_auto_aligner ? "true" : "false");
    fprintf(out,
            "             --ensemble-models LIST [%-7s] sequential multi-model ROVER ensemble "
            "(comma-separated `model` or `backend:model` specs, issue #712)\n",
            params.ensemble_models.c_str());
    fprintf(out,
            "             --ensemble-compare-json PATH [%-7s] write deterministic ROVER comparison JSON "
            "(per-model transcripts, agreement, confusion slots)\n",
            params.ensemble_compare_json.c_str());
    fprintf(out,
            "             --ensemble-cascade     [%-7s] early-exit after Stage-1 (first 2 models) when "
            "normalized agreement >= --ensemble-agree-threshold\n",
            params.ensemble_cascade ? "true" : "false");
    fprintf(out,
            "             --ensemble-agree-threshold F [%-7.2f] Stage-1 agreement threshold in [0,1] for "
            "--ensemble-cascade\n",
            params.ensemble_agree_threshold);
    fprintf(out, "             --ensemble-pivot MODE  [%-7s] ROVER pivot selection: medoid|primary\n",
            params.ensemble_pivot.c_str());
    fprintf(out, "             --ensemble-tokenizer M [%-7s] ROVER tokenization: auto|whitespace|char\n",
            params.ensemble_tokenizer.c_str());
    fprintf(out,
            "             --ensemble-rescore     [%-7s] cross-score disagreeing hypotheses via teacher-forced "
            "NLL (Bayes-MBR)\n",
            params.ensemble_rescore ? "true" : "false");
    fprintf(out, "             --ensemble-rescore-temp F [%-6.2f] softmax temperature for --ensemble-rescore\n",
            params.ensemble_rescore_temp);
    fprintf(out,
            "             --ensemble-ger-model PATH [%-5s] local LLM GGUF for constrained span-level GER on "
            "disagreeing ensemble spans\n",
            params.ensemble_ger_model.c_str());
    fprintf(out,
            "             --ensemble-ger-glossary CSV [%-3s] comma-separated domain terms/hotwords for "
            "--ensemble-ger-model\n",
            params.ensemble_ger_glossary.c_str());
    fprintf(out,
            "             --ensemble-reverse-model SPEC [%-1s] ENS05: reverse acoustic verifier backend:model "
            "for bidirectional Bayes-READ fusion\n",
            params.ensemble_reverse_model.c_str());
    fprintf(out, "             --ensemble-reverse-weight F [%-4.2f] relative weight on reverse acoustic discrepancy\n",
            params.ensemble_reverse_weight);
    fprintf(out,
            "             --denoise              [%-7s] apply built-in RNNoise enhancement before ASR "
            "(16 kHz mono)\n",
            params.denoise ? "true" : "false");
    fprintf(out,
            "             --denoise-mix F        [%-7.2f] dry/wet observation-adding ratio in [0,1] "
            "(0.5 = 50/50 blend, 1.0 = full wet)\n",
            params.denoise_mix);
    fprintf(out,
            "             --denoise-snr-gate dB  [%-7.1f] skip --denoise when estimated SNR >= dB "
            "(<= -100 always runs)\n",
            params.denoise_snr_gate);
    fprintf(out,
            "             --strict-timed-export  [%-7s] CRVS03: reject SRT/VTT export when timestamps are "
            "absent/fictitious/invalid (plain text still emitted)\n",
            params.strict_timed_export ? "true" : "false");
    fprintf(out, "             --timing-contract-json PATH [%-4s] CRVS03: write crispasr.timing.v1 contract JSON\n",
            params.timing_contract_json.c_str());
    fprintf(out,
            "             --return-logits         [%-7s] write dense CTC logits as a sidecar "
            ".ctc-logits.json when supported\n",
            params.return_logits ? "true" : "false");
    fprintf(
        out,
        "  --lid-backend NAME                [%-7s] language-detect backend: whisper|silero|firered|ecapa|probe|off "
        "(for non-native backends). 'probe' asks the ASR model itself (cohere), which needs no second model and can "
        "only return a language that model supports\n",
        params.lid_backend.c_str());
    fprintf(out, "  --lid-model FNAME                 [%-7s] optional LID model path (default ggml-tiny.bin)\n",
            params.lid_model.c_str());
    fprintf(out,
            "  --lid-full-recording              [%-7s] opt in to language detection across all 15 s windows; "
            "duration-weighted vote (default: first 15 s)\n",
            params.lid_full_recording ? "true" : "false");
    fprintf(out,
            "  --lid-on-transcript FNAME         [%-7s] post-ASR text LID. Path or "
            "'auto[:cld3|glotlid|lid-fasttext176]' (default cld3, auto-downloaded). "
            "Emits lang=<code>\\tconf=<x>\\tbackend=<n> to stderr.\n",
            params.lid_on_transcript.c_str());
    fprintf(out,
            "  --diarize-method NAME             [%-7s] diarize method: "
            "energy|xcorr|vad-turns|sherpa|pyannote|ecapa|foxnose|sortformer\n",
            params.diarize_method.c_str());
    fprintf(out,
            "                                             energy/xcorr: stereo channel split; vad-turns: gap-based "
            "turn proxy (mono)\n");
    fprintf(out, "                                             pyannote: native GGUF segmentation only (experimental — "
                 "no speaker embeddings or clustering, IDs are not stable across long files; for reliable diarization "
                 "use sherpa/ecapa)\n");
    fprintf(out, "                                             sherpa/ecapa: external sherpa-onnx subprocess with "
                 "segmentation + speaker embedding + clustering\n");
    fprintf(out, "                                             sortformer: NVIDIA Nemotron-3-Diarization, end-to-end, "
                 "up to 8 speakers in arrival order, 10 ms resolution (one global pass; model: --diarize-model)\n");
    fprintf(out,
            "  --diarize-model PATH              [%-7s] GGUF for --diarize-method sortformer (a sortformer GGUF; "
            "'auto' fetches nvidia/Nemotron-3-Diarization q8_0, OpenMDW-1.1)\n",
            params.diarize_model.empty() ? "auto" : params.diarize_model.c_str());
    fprintf(out,
            "  --sortformer-mode MODE            [%-7s] sortformer chunk schedule: offline | low_latency (1.04 s) | "
            "very_low_latency (0.64 s) | ultra_low_latency (0.32 s)\n",
            params.sortformer_mode.empty() ? "offline" : params.sortformer_mode.c_str());
    fprintf(out,
            "  --diarize-embedder MODEL          [%-7s] speaker-embedding model used to cluster pyannote local "
            "tracks into globally stable speaker IDs. Pluggable; known aliases: 'auto' / 'titanet' (192-d "
            "TitaNet-Large) and 'indextts' / 'indextts-bigvgan' / 'ecapa' (512-d IndexTTS-BigVGAN ECAPA-TDNN). "
            "Pass a .gguf path to load directly. When unset, --diarize-method pyannote labels are local to each "
            "forward pass (#107).\n",
            params.diarize_embedder.empty() ? "off" : params.diarize_embedder.c_str());
    fprintf(out, "  --diarize-speakers                [opt-in ] convenience alias: enable --diarize + pyannote "
                 "segmentation + session-scoped speaker clustering for stable per-recording (speaker N) labels. "
                 "Transient only: identifies no one, no voiceprint database, no names stored. See "
                 "docs/diarization-speakers.md\n");
    fprintf(out,
            "  --speaker-db DIR                  [%-7s] directory of enrolled voiceprint profiles (<name>.spkr). "
            "Identification runs per global speaker cluster and ONLY against the closed roster named via "
            "--expect-speakers; requires --speaker-db-consent. See docs/diarization-speakers.md\n",
            params.speaker_db.c_str());
    fprintf(out,
            "  --expect-speakers NAMES           [%-7s] comma-separated enrolled participants you assert are "
            "present in this recording (e.g. \"Alice,Bob\"). REQUIRED with --speaker-db: matching is a "
            "claimed-participant confirmation, never an open who-is-this search. Unmatched clusters keep "
            "anonymous (speaker N) labels\n",
            params.expect_speakers.c_str());
    fprintf(out,
            "  --enroll-speaker NAME             [%-7s] enroll the input audio as NAME into --speaker-db "
            "and exit. Requires --speaker-db-consent (records the consent attestation in the profile)\n",
            params.enroll_speaker.c_str());
    fprintf(out,
            "  --speaker-threshold X, -st X      [%-7.2f] cosine threshold for cluster-to-profile matching "
            "(below it a cluster stays anonymous)\n",
            params.speaker_threshold);
    fprintf(out,
            "  --titanet-model PATH              [%-7s] TitaNet GGUF for enrollment/identification "
            "embeddings (default: auto-download)\n",
            params.titanet_model.c_str());
    fprintf(out,
            "  --speaker-db-consent              [%-7s] REQUIRED to use the biometric named-profile path "
            "(--enroll-speaker / --speaker-db). Affirms you have a lawful basis (GDPR Art. 9) and explicit "
            "consent from every enrolled person. Not needed for --diarize-speakers / --diarize-embedder.\n",
            params.speaker_db_consent ? "on" : "off");
    fprintf(out,
            "  --diarize-cluster-threshold X     [%-7.2f] cosine merge threshold for --diarize-embedder clustering "
            "(higher = more distinct clusters, lower = more merged)\n",
            params.diarize_cluster_threshold);
    fprintf(out, "  --diarize-max-speakers N          [%-7d] hard cap on cluster count for --diarize-embedder\n",
            params.diarize_max_speakers);
    fprintf(out,
            "  --sherpa-bin PATH                 [%-7s] sherpa-onnx-offline-speaker-diarization binary (default: in "
            "PATH)\n",
            params.sherpa_bin.c_str());
    fprintf(out, "  --sherpa-segment-model PATH       [%-7s] sherpa pyannote segmentation ONNX\n",
            params.sherpa_segment_model.c_str());
    fprintf(out, "  --sherpa-embedding-model PATH     [%-7s] sherpa speaker embedding ONNX\n",
            params.sherpa_embedding_model.c_str());
    fprintf(out, "  --sherpa-num-clusters N           [%-7d] sherpa cluster count (0 = auto)\n",
            params.sherpa_num_clusters);
    fprintf(out, "  --cache-dir DIR                   [%-7s] override auto-download cache directory\n",
            params.cache_dir.empty() ? "default" : params.cache_dir.c_str());
    fprintf(out, "  --auto-download                   [%-7s] auto-download missing models without prompting\n",
            params.auto_download ? "true" : "false");
    fprintf(out, "  -hfr REPO, --hf-repo OWNER/REPO[:FILE]    fetch model from arbitrary HuggingFace repo "
                 "(llama-server-compatible). e.g. --hf-repo cstr/parakeet-tdt-0.6b-v3-GGUF -m "
                 "parakeet-tdt-0.6b-v3-q4_k.gguf, or the shorthand --hf-repo "
                 "cstr/parakeet-tdt-0.6b-v3-GGUF:parakeet-tdt-0.6b-v3-q4_k.gguf. Implies --auto-download.\n");
    fprintf(out,
            "  -hff FNAME, --hf-file FNAME       %-7s   filename within --hf-repo (alternative to "
            "the OWNER/REPO:FILE shorthand)\n",
            "");
    fprintf(out, "  --dry-run-resolve                 [%-7s] print resolved model / companion paths and exit\n",
            params.dry_run_resolve ? "true" : "false");
    fprintf(out, "  --dry-run-ignore-cache            [%-7s] dry-run as if cache were empty\n",
            params.dry_run_ignore_cache ? "true" : "false");
    fprintf(out, "  --alt                             [%-7s] show alternative token candidates with probabilities\n",
            params.show_alternatives ? "true" : "false");
    fprintf(out, "  --alt-n N                         [%-7d] number of alternatives per token\n",
            params.n_alternatives);
    fprintf(out, "  --stream                          [%-7s] streaming mode: read raw s16le PCM from stdin\n",
            params.stream ? "true" : "false");
    fprintf(out, "  --mic                             [%-7s] capture from default microphone (implies --stream)\n",
            params.mic ? "true" : "false");
    fprintf(out, "  --live                            [%-7s] continuous live transcription (implies --mic --stream)\n",
            params.stream_continuous ? "true" : "false");
    fprintf(out, "  --monitor                         [%-7s] show unicode progress symbols during streaming\n",
            params.stream_monitor ? "true" : "false");
    fprintf(out,
            "  --live-translate                  [%-7s] live microphone transcription + sentence-by-sentence "
            "translation (implies --mic --stream --vad; pair with -l SRC and --tr-tl TGT)\n",
            params.live_translate ? "true" : "false");
    fprintf(
        out,
        "  --translate-model FNAME           [%-7s] text translator (m2m100 / marian / madlad GGUF, a translation LLM "
        "hy-mt2 / hy-mt3 / index-translate / plamo-3-translate, or 'auto') run behind a streaming recogniser; enables "
        "translation on --stream / --mic too, and serves --text when it is a translation LLM\n",
        params.translate_model.c_str());
    fprintf(
        out,
        "  --translate-backend NAME          [%-7s] translator: m2m100, marian, madlad, or llm (a translation chat LLM "
        "GGUF such as Hy-MT3); default: detect from the model\n",
        params.translate_backend.c_str());
    fprintf(out, "  --translate-prompt TEXT                     llm translator prompt: hy-mt2 (also Hy-MT3), "
                 "index-translate, plamo "
                 "(PLaMo 3 Translate, PFML3), or a template with {src} {tgt} {text} (default: by model file name, "
                 "else hy-mt2)\n");
    fprintf(out, "  --translate-context TEXT|@FILE              PLaMo 3 Translate: reference context for the source "
                 "(surrounding text, the situation); @FILE reads it from a file\n");
    fprintf(out,
            "  --translate-glossary FILE                   PLaMo 3 Translate: glossary, one 'term<TAB>translation' "
            "or 'term = translation' per line ('#' comments)\n");
    fprintf(out, "  --translate-style plain|polite              PLaMo 3 Translate: Japanese style (da/dearu or "
                 "desu/masu); needs target ja\n");
    fprintf(out,
            "  --translate-history N             [%-7d] PLaMo 3 Translate: give each translation the last N "
            "translated sentences (source + translation) as history; live: committed sentences only; a file "
            "transcript: the previous segments; --text: one segment per line (0 = off)\n",
            params.translate_history);
    fprintf(out,
            "  --translate-revise MODEL                    live translation slow pass: re-translate each finished "
            "paragraph with this translation LLM (hy-mt2, hy-mt3, index-translate, plamo-3-translate, or a GGUF) and "
            "replace the fast translations\n");
    fprintf(out, "  --translate-revise-asr MODEL                with --translate-revise: re-transcribe each finished "
                 "utterance with this slower recogniser first (a GGUF or a registry name, e.g. canary)\n");
    fprintf(out,
            "  --translate-view inplace|scroll             terminal view: inplace redraws the transcript so revisions "
            "replace text where it stands (default with --translate-revise); scroll appends\n");
    fprintf(out,
            "  --translate-revise-backlog N      [%-7d] paragraphs queued for the slow pass before the oldest is "
            "dropped\n",
            params.translate_revise_backlog);
    fprintf(out,
            "  --translate-beam N                [%-7d] translator beam size (1 = greedy, fastest); 0 = the "
            "translator's default\n",
            params.translate_beam);
    fprintf(out,
            "  --translate-batch N               [%-7d] file input with a translation LLM: translate up to N "
            "segments at once (1 = one by one)\n",
            params.translate_batch);
    fprintf(out,
            "  --no-translate-drafts             [%-7s] translate committed sentences only, no draft of the open "
            "one\n",
            params.translate_drafts ? "false" : "true");
    fprintf(out,
            "  --stream-session                  [%-7s] live translation: drive the recogniser's incremental "
            "session (nemotron, qwen3, vibevoice-streaming) instead of re-decoding each step\n",
            params.stream_session ? "true" : "false");
    fprintf(out,
            "  --stream-realtime                 [%-7s] input is real time: read the whole backlog per step when "
            "decoding falls behind (implied by --live-translate)\n",
            params.stream_realtime ? "true" : "false");
    fprintf(out, "  --server                          [%-7s] run as HTTP server (persistent model, POST /inference)\n",
            params.server ? "true" : "false");
    fprintf(out, "  --host HOST                       [%-7s] server bind address\n", params.server_host.c_str());
    fprintf(out, "  --port PORT                       [%-7d] server port\n", params.server_port);
    fprintf(out,
            "  --server-workers N                [%-7d] server: N>1 loads N model instances so pure-ASR "
            "requests run concurrently (N× memory; see docs/concurrency.md)\n",
            params.server_workers);
    fprintf(out,
            "  --ws-port PORT                    [%-7d] server: real-time WebSocket ASR streaming port "
            "(-1 off, 0 = port+1)\n",
            params.server_ws_port);
    fprintf(out,
            "  --wyoming-port PORT               [%-7d] server: Wyoming protocol TCP port for Home "
            "Assistant Assist (-1 off)\n",
            params.wyoming_port);
    fprintf(out, "  --api-keys K1,K2                  [%-7s] comma-separated server API keys\n",
            params.server_api_keys.empty() ? "" : "(set)");
    fprintf(
        out,
        "  --no-warmup                       [%-7s] server: skip startup warmup (workaround for Vulkan hangs, #165)\n",
        params.no_warmup ? "true" : "false");
    fprintf(out, "  --stream-step N                   [%-7d] chunk size in ms for streaming\n", params.stream_step_ms);
    fprintf(out, "  --stream-length N                 [%-7d] rolling context window cap in ms (true rolling buffer)\n",
            params.stream_length_ms);
    fprintf(out,
            "  --stream-keep N                   [%-7d] (legacy, no-op since #84) overlap to keep between chunks\n",
            params.stream_keep_ms);
    fprintf(out, "  --stream-json                     [%-7s] emit JSON-Lines partial/final/silence events on stdout\n",
            params.stream_json ? "true" : "false");
    fprintf(out, "  --stream-final-on-silence-ms N    [%-7d] trailing silence (ms) that promotes a partial to final\n",
            params.stream_final_silence_ms);
    fprintf(out,
            "  --stream-vad-merge-gap-ms N       [%-7d] JSON+VAD close-gap merge in ms; clamped below final silence\n",
            params.stream_vad_merge_gap_ms);
    fprintf(out,
            "  --stream-partial-decode-ms N      [%-7d] JSON+VAD minimum interval between partial ASR decodes; 0 = "
            "every step\n",
            params.stream_partial_decode_ms);
    fprintf(out,
            "  --stream-partial-tail-sec N       [%-7d] JSON+VAD cap partial decodes to the last N s of the open "
            "utterance (0 = full slice)\n",
            params.stream_partial_tail_sec);
    fprintf(out, "  --stream-punc MODE                [%-7s] JSON+VAD FireRedPunc mode: off, final, or partial\n",
            params.stream_punc.c_str());
    fprintf(out,
            "  --stream-final-mode MODE          [%-7s] final.text source: 'redecode' (re-runs on the utterance "
            "PCM, best quality) or 'prefix' (LCP-accumulated, no extra encoder pass)\n",
            params.stream_final_mode.c_str());
    fprintf(out, "  --stream-utterance-max-sec N      [%-7d] cap on per-utterance PCM buffer in redecode mode\n",
            params.stream_utterance_max_sec);
    fprintf(out, "  --firered-vad-debug               [%-7s] enable FireRed VAD probability/fbank stderr dumps\n",
            params.firered_vad_debug ? "true" : "false");
    fprintf(out, "  -n N,      --max-new-tokens N     [%-7d] max new tokens for LLM backends\n", params.max_new_tokens);
    fprintf(out, "             --frequency-penalty F  [%-7.2f] penalize repeated generated tokens on AR backends\n",
            params.frequency_penalty);
    fprintf(out, "  -ck N,     --chunk-seconds N      [%-7d] fallback chunk size when VAD is disabled\n",
            params.chunk_seconds);
    fprintf(out, "             --chunk-overlap F      [%-7.1f] overlap context (sec) at chunk boundaries\n",
            params.chunk_overlap_seconds);
    fprintf(out,
            "             --att-context L,R      [%-7s] parakeet/canary local-attention window in encoder "
            "frames (~80ms ea) — true windowed attn (O(T*window) mem, NeMo rel_pos_local_attn); "
            "-1,-1 = full. CRISPASR_FC_WINDOWED_ATTN=0 forces legacy masked-full\n",
            "model");
    fprintf(out,
            "             --hikari-stride N      [%-7d] hikari strided encoder refresh interval (0 = exact, K>0)\n",
            params.hikari_refresh_stride);
    fprintf(out, "             --lcs-dedup VAL        [%-7s] sub-word LCS dedup across chunk boundaries: auto|on|off\n",
            params.lcs_dedup.c_str());
    fprintf(out,
            "             --lcs-min-length N     [%-7d] minimum LCS length to act on (raise on long-silence audio)\n",
            params.lcs_min_length);
    fprintf(out, "             -m auto                        download a default model for the chosen backend\n");
    // Text-To-Speech (TTS) parameters — vibevoice and qwen3-tts backends
    fprintf(out, "\nSpeech-to-speech (S2S) options:\n");
    fprintf(out, "             --s2s                   [%-7s] speech-to-speech mode: audio input → audio output\n",
            params.s2s ? "true" : "false");
    fprintf(out,
            "             --s2s-output FNAME      [%-7s] output path: .wav, .mp3, .m4a, .mp4, .aac, .opus (default: "
            "s2s_output.wav)\n",
            params.s2s_output.c_str());

    fprintf(out, "\nText-to-speech (TTS) options:\n");
    fprintf(out,
            "             --tts \"TEXT\"            synthesise TEXT and write audio to --tts-output (24 kHz mono)\n");
    fprintf(out,
            "             --tts-output FNAME      [%-7s] output path: .wav, .mp3, .m4a, .mp4, .aac, .opus (default: "
            "tts_output.wav)\n",
            params.tts_output.c_str());
    fprintf(out, "             --wav-format FMT        [%-7s] WAV sample format: pcm16 (default), pcm24, or f32\n",
            params.wav_format.c_str());
    fprintf(
        out,
        "             --tts-verify            [%-7s] opt-in ASR-verified synthesis with bounded per-segment retries\n",
        params.tts_verify ? "true" : "false");
    fprintf(out,
            "             --tts-verify-attempts N [%-7d] max attempts per segment when --tts-verify is set (1..10)\n",
            params.tts_verify_attempts);
    fprintf(out, "             --tts-verify-asr NAME   [%-7s] ASR backend used by --tts-verify (default: whisper)\n",
            params.tts_verify_asr.empty() ? "whisper" : params.tts_verify_asr.c_str());
    fprintf(out, "             --tts-verify-max-wer F  [%-7.2f] max WER threshold for --tts-verify acceptance\n",
            params.tts_verify_max_wer);
    fprintf(out,
            "             --tts-crossfade-ms N    [%-7d] equal-power crossfade join between TTS chunks (0 = silence)\n",
            params.tts_crossfade_ms);
    fprintf(out, "             --tts-normalize-loudness[%-7s] bounded RMS loudness normalization on TTS chunks\n",
            params.tts_normalize_loudness ? "true" : "false");
    fprintf(out, "             --tts-stream            stream s16le mono PCM to stdout per sentence (pipe to a "
                 "player); logs stay on stderr\n");
    fprintf(out,
            "             --voice PATH            [%-7s] voice prompt: GGUF voice pack or reference WAV\n"
            "                                                 (.wav → 1.5B WAV cloning; .gguf → voice pack)\n",
            params.tts_voice.c_str());
    fprintf(
        out,
        "  --consent-log PATH                [       ] append every [CONSENT] audit record to PATH as JSON Lines,\n"
        "                                              in addition to stderr. Tamper-resistance is the storage's\n"
        "                                              job (append-only perms / WORM / SIEM), not this flag's.\n"
        "             --i-have-rights                    required for voice cloning and for --make-ref; attests "
        "consent\n"
        "             --accept-license TAG                accept a restricted model licence (SPDX tag, or 'all');\n"
        "                                                required before downloading cc-by-nc-*/gemma/llama* weights\n"
        "                                                 of the cloned speaker or that it is your own voice\n"
        "             --speaker-identity VALUE            whose voice a PRESET voice is: real_person | synthetic |\n"
        "                                                unknown. real_person adds the audible AI disclosure\n"
        "                                                (Art. 50(4)); it does NOT require --i-have-rights\n"
        "             --no-spoken-disclaimer              skip audible AI-disclosure prefix on voice-cloned\n"
        "                                                 output (watermark + C2PA provenance still applied)\n"
        "             --no-watermark                     disable AI-content audio watermark on TTS output;\n"
        "                                                 marking responsibility then rests with the operator.\n"
        "                                                 REQUIRES --accept-marking-responsibility. Honored only\n"
        "                                                 when the output still carries a C2PA manifest\n"
        "                                                 (WAV/MP3/M4A/MP4); for raw .aac/.opus and --tts-stream\n"
        "                                                 it is overridden (watermark kept) so no CLI output is\n"
        "                                                 ever fully unmarked.\n"
        "             --no-c2pa                          disable C2PA Content Credentials signing on synthesized\n"
        "                                                 output. REQUIRES --accept-marking-responsibility. On the\n"
        "                                                 CLI the audio watermark is then forced on (watertight);\n"
        "                                                 on the server the operator takes on the marking duty.\n"
        "             --accept-marking-responsibility   explicit attestation REQUIRED to honor any provenance\n"
        "                                                 opt-out (--no-watermark / --no-spoken-disclaimer /\n"
        "                                                 --no-c2pa): you affirm AI-content marking/disclosure\n"
        "                                                 duty is yours.\n");
    fprintf(out, "             --ref-text \"TEXT\"        reference transcription (qwen3-tts/f5-tts/cosyvoice3-tts; "
                 "auto-transcribed if omitted)\n");
    fprintf(out, "             --ref-asr BACKEND       [%-7s] ASR backend for auto-transcribing ref audio\n",
            params.tts_ref_asr.empty() ? "whisper" : params.tts_ref_asr.c_str());
    fprintf(out, "             --instruct \"TEXT\"        natural-language voice/style description "
                 "(qwen3-tts: VoiceDesign = voice description; CustomVoice = style control)\n");
    fprintf(out, "             --tts-phonemes \"IPA\"     synthesize these phonemes verbatim, skipping the "
                 "G2P (kokoro; use to A/B a pronunciation against another implementation)\n");
    fprintf(
        out,
        "             --make-ref                create a TADA voice reference GGUF (with --voice <audio.wav>\n"
        "                                                 --ref-text \"transcript\" [--make-ref-output path.gguf])\n"
        "                                       (TADA also clones inline: --tts \"…\" --voice ref.wav --ref-text "
        "\"…\")\n");
    fprintf(out,
            "             --align                   forced-alignment word timestamps via the TADA aligner\n"
            "                                                 (--voice <audio.wav> --ref-text \"transcript\"\n"
            "                                                 [--align-format srt|json|plain] [--align-output f])\n"
            "             --align-only              standalone CTC forced alignment (issue #217)\n"
            "                                                 (-am <aligner.gguf> -f <audio> --ref-text \"text\"\n"
            "                                                 or --text-file <file.txt|.srt|.json|->)\n"
            "                                                 --text-file - reads from stdin (auto-detects format);\n"
            "                                                 .json accepts CrispASR --output-json transcription\n"
            "                                                 -m/--backend, --vad, --max-len are unused here\n"
            "             --ultra-head FNAME        optional Ultra local-head GGUF for --align-only\n"
            "             --align-granularity G     [auto   ] align-only output units: auto|word|segment\n"
            "                                                 (segment = re-timed input cues/segments;\n"
            "                                                 auto = segment for .srt/.json, word otherwise)\n");
    fprintf(out, "             --codec-model FNAME      codec / companion GGUF (defaults to sibling/cache/registry)\n");
    fprintf(out, "             --codec-quant Q          [%-7s] preferred quant for registry companion resolution\n",
            params.tts_codec_quant.c_str());
    fprintf(out, "             --voice-dir PATH         server: dir of <name>.wav (+ <name>.txt) or "
                 "<name>.gguf voice profiles for POST /v1/audio/speech\n");
    fprintf(out,
            "             --tts-max-input-chars N  [%-7d] server: cap on /v1/audio/speech `input` "
            "length (0 = no cap)\n",
            params.tts_max_input_chars);
    fprintf(out,
            "             --g2p-dict SOURCE        [%-7s] G2P dict: 'olaph' (MIT), 'open-dict' (CC-BY-SA), or path to "
            "file\n",
            params.g2p_dict.empty() ? "olaph" : params.g2p_dict.c_str());
    fprintf(out, "             --watermark-model PATH|auto      AudioSeal GGUF for neural watermarking "
                 "('auto' downloads it; upgrades built-in spread-spectrum)\n");
    fprintf(out, "             --detect-watermark PATH          read WAV file and detect AI watermark "
                 "(prints confidence + exits)\n");
    fprintf(out, "             --c2pa-cert PATH                 X.509 cert for C2PA Content Credentials signing\n"
                 "             --c2pa-key PATH                  private key for C2PA signing. When built with "
                 "C2PA and no cert is given, WAV/MP3 output is signed by default with a bundled self-signed "
                 "cert (AAC/Opus can't embed C2PA). Provide your own CA-issued cert for a trusted identity\n");
    fprintf(out, "             --cors-origin ORIGIN     server: opt-in CORS for browser clients "
                 "('*' for any, or scheme://host[:port])\n");
    fprintf(out, "             --chat-model PATH        server: enable POST /v1/chat/completions backed by "
                 "this GGUF chat model (independent of --model)\n");
    fprintf(out, "             --chat-ctx N             [%-7d] server: context window in tokens for the chat model\n",
            params.chat_n_ctx);
    fprintf(out,
            "             --chat-gpu-layers N      [%-7d] server: GPU layers for the chat model "
            "(-1 = all, 0 = CPU only)\n",
            params.chat_n_gpu_layers);
    fprintf(out, "             --separate-model PATH    server: enable POST /v1/audio/separation backed by "
                 "this GGUF (htdemucs or mel-band-roformer; independent of --model)\n");
    fprintf(out,
            "             --mtsidon-batch-speakers [%-7s] MT-Sidon: restore all speakers in one batched "
            "pass (faster, K x activation VRAM; env CRISPASR_MTSIDON_BATCH_SPEAKERS=1)\n",
            params.mtsidon_batch_speakers ? "on" : "off");
    fprintf(out,
            "             --mtsidon-match-input-level [%-7s] MT-Sidon: scale tracks to sum to the raw "
            "input RMS (alias --match-input-level; env CRISPASR_MTSIDON_MATCH_INPUT_LEVEL=1)\n",
            params.mtsidon_match_input_level ? "on" : "off");
    fprintf(out,
            "             --tts-steps N            [%-7d] diffusion/ODE steps (vibevoice 10-20; irodori 40; "
            "chatterbox/f5/tada)\n",
            params.tts_steps);
    fprintf(out,
            "             --tts-min-speech-tokens N [%-6d] floor on generated audio length (moss-tts, "
            "moss-tts-local). Units are the backend's AR decode step, NOT samples or ms: one codec frame, "
            "12.5 Hz on the shipped models, so 80 ms each and N=25 floors at ~2 s. -1 = model default\n",
            params.tts_min_speech_tokens);
    fprintf(out,
            "             --tts-max-speech-tokens N [%-6d] cap on generated audio length in the same steps "
            "(chatterbox, moss-tts, moss-tts-local, parler-tts). -1 = model default\n",
            params.tts_max_speech_tokens);
    fprintf(out,
            "             --tts-top-k, --top-k N   [%-7s] top-k cutoff (dia/tada/chatterbox/moss-tts/moss-diarize); "
            "0 disables filtering\n",
            "default");
    fprintf(out,
            "             --tts-top-p, --top-p X   [%-7s] nucleus threshold "
            "(dia/tada/chatterbox/orpheus/moss-tts/moss-diarize); "
            "1 disables filtering\n",
            "default");
    fprintf(out,
            "             --tts-repetition-penalty X [%-7s] repetition penalty "
            "(orpheus/tada/chatterbox/moss-tts/bt2-tts); 1 = none\n",
            "default");
    fprintf(out,
            "             --tts-cfg-scale X        [%-7s] TTS CFG guidance scale "
            "(vibevoice/chatterbox/f5/tada/irodori/bt2-tts; "
            "irodori: text CFG (default 3.0); speaker CFG via CRISPASR_IRODORI_CFG_SPEAKER; "
            "bt2-tts: applies with --tts-instruct (default 1 = unguided, try 4); "
            "vibevoice: 0 = model default, try 1.5 or a new --seed to re-roll BGM onsets)\n",
            "default");
    fprintf(
        out,
        "             --tts-speed X            [%-7.2f] speaking-rate multiplier (kokoro/omnivoice/f5/piper/melotts/"
        "fastpitch): >1 faster/shorter, <1 slower/longer\n",
        params.tts_speed);
    fprintf(out, "             --tts-pitch-shift HZ     [%-7.1f] add HZ to the predicted pitch (fastpitch)\n",
            params.tts_pitch_shift);
    fprintf(out,
            "             --tts-duration X         [%-7s] EXACT target duration in seconds (omnivoice): wins over the "
            "text/rate estimate; 0 = estimate\n",
            "0");
    fprintf(out, "             --tts-trim-silence       [%-7s] trim leading silence from TTS output\n",
            params.tts_trim_silence ? "true" : "false");
    fprintf(out,
            "             --tts-pad-silence-ms N   [%-7d] prepend N ms of silence (useful for VLC C2PA buffer drop)\n",
            params.tts_pad_silence_ms);
    fprintf(out, "             --tts-play               [%-7s] play synthesised audio on the local speaker\n",
            params.tts_play ? "true" : "false");
    fprintf(out, "             --tts-play-device N      [%-7d] speaker device index (-1 = default)\n",
            params.tts_play_device);
    // Text-to-text translation (m2m100)
    fprintf(out, "\nText-to-text translation (m2m100) options:\n");
    fprintf(out,
            "             --text \"TEXT\"           translate TEXT and write result to stdout "
            "(use with --backend m2m100, or --translate-model hy-mt2 / hy-mt3 / index-translate / plamo-3-translate; "
            "pair with -sl / -tl)\n");
    fprintf(out, "             --tr-sl LANG / --tr-tl LANG\n"
                 "                                        translator-stage source/target language "
                 "(falls back to -sl / -tl); only needed for 2-stage pipelines where the primary "
                 "backend's -sl/-tl mean something else\n");
    fprintf(out, "             --translate-max-tokens N [%-7d] max output tokens for the translator stage\n",
            params.translate_max_tokens);
    // Voice Activity Detection (VAD) parameters
    fprintf(out, "\nVoice Activity Detection (VAD) options:\n");
    fprintf(out, "             --vad                           [%-7s] enable Voice Activity Detection (VAD)\n",
            params.vad ? "true" : "false");
    fprintf(out, "  -vm FNAME, --vad-model FNAME               [%-7s] VAD model: a path, or one of %s\n",
            params.vad_model.c_str(), crispasr_vad_model_keywords());
    fprintf(out, "  -vt N,     --vad-threshold N               [%-7.2f] VAD threshold for speech recognition\n",
            params.vad_threshold);
    fprintf(out, "  -vspd N,   --vad-min-speech-duration-ms  N [%-7d] VAD min speech duration (ms)\n",
            params.vad_min_speech_duration_ms);
    fprintf(out, "  -vsd N,    --vad-min-silence-duration-ms N [%-7d] VAD min silence duration (to split segments)\n",
            params.vad_min_silence_duration_ms);
    fprintf(out, "  -vmsd N,   --vad-max-speech-duration-s   N [%-7s] VAD max speech duration (auto-split longer)\n",
            params.vad_max_speech_duration_s == FLT_MAX ? std::string("FLT_MAX").c_str()
                                                        : std::to_string(params.vad_max_speech_duration_s).c_str());
    fprintf(out, "  -vp N,     --vad-speech-pad-ms           N [%-7d] VAD speech padding (extend segments)\n",
            params.vad_speech_pad_ms);
    fprintf(out,
            "  -vo N,     --vad-samples-overlap         N [%-7.2f] VAD samples overlap (seconds between segments)\n",
            params.vad_samples_overlap);
    fprintf(out,
            "             --vad-export FILE            [%-7s] write computed VAD/chunk boundaries to FILE (JSON)\n",
            params.vad_export_file.empty() ? "none" : params.vad_export_file.c_str());
    fprintf(
        out,
        "             --vad-import FILE            [%-7s] read segment boundaries from FILE instead of running VAD\n"
        "             --vad-import-strict          [%-7s] refuse (not warn) if the file's chunk length differs\n"
        "             --vad-export-raw FILE        [%-7s] export RAW speech segments (chunk-independent, re-chunked on "
        "import)\n",
        params.vad_import_file.empty() ? "none" : params.vad_import_file.c_str(),
        params.vad_import_strict ? "true" : "false", params.vad_export_raw ? "true" : "false");
    fprintf(out,
            "             --strict-pipeline            [%-7s] #311: non-zero exit if an explicitly-requested aux stage "
            "(VAD/-vm, aligner/-am, --punc-model) fails to load or produce its output (a stage that ran and found no "
            "speech is still success)\n"
            "             --require-vad                [%-7s] force VAD-load-success requirement (needs --vad/-vm)\n"
            "             --require-word-timestamps    [%-7s] fail if any non-empty segment lacks word timestamps\n"
            "             --require-punctuation        [%-7s] force punctuation-model-load requirement (needs "
            "--punc-model)\n",
            params.strict_pipeline ? "true" : "false", params.require_vad ? "true" : "false",
            params.require_word_timestamps ? "true" : "false", params.require_punctuation ? "true" : "false");
    fprintf(out,
            "             --separate                  [%-7s] source separation task; writes <input>_<stem>.wav "
            "(mel-band-roformer / htdemucs / mtsidon for one track per speaker, arch auto-detected)\n",
            params.separate ? "true" : "false");
    fprintf(out, "             --stems LIST                [%-7s] comma-separated stems to write (default all)\n",
            params.stems.empty() ? "all" : params.stems.c_str());
    fprintf(out,
            "             --sep-output-dir DIR        [%-7s] directory for separated stems (default: next to "
            "input)\n",
            params.sep_output_dir.empty() ? "none" : params.sep_output_dir.c_str());
    fprintf(out,
            "             --turns                     [%-7s] turn-taking for voice agents: prints when the user has "
            "finished, interrupts or only responds shortly (left channel: user, right: agent; Euphon VAD-R)\n",
            params.turns ? "true" : "false");
    fprintf(out, "             --turns-format FMT          [%-7s] text, or json: one object per line\n",
            params.turns_format.empty() ? "text" : params.turns_format.c_str());
    fprintf(out,
            "             --turns-set NAME=N          [%-7s] change a threshold, e.g. eot_threshold=0.5; "
            "repeatable\n",
            params.turns_options.empty() ? "model" : "set");
    fprintf(out,
            "             --pitch                     [%-7s] pitch (F0) task; prints time_ms/f0_hz/voiced_prob per "
            "frame (crepe, arch auto-detected)\n",
            params.pitch ? "true" : "false");
    fprintf(out, "             --pitch-format FMT          [%-7s] pitch output format: text or json\n",
            params.pitch_format.empty() ? "text" : params.pitch_format.c_str());
    fprintf(out, "             --pitch-hop-ms MS           [%-7.1f] pitch analysis hop in milliseconds\n",
            params.pitch_hop_ms);
    fprintf(out,
            "             --piano                     [%-7s] note-event transcription; prints "
            "onset/offset/midi/name/velocity per note (piano-transcription / basic-pitch / mt3 "
            "multi-instrument, arch auto-detected)\n",
            params.piano ? "true" : "false");
    fprintf(out,
            "             --piano-format FMT          [%-7s] note output format: text, json or midi "
            "(midi writes a multi-track .mid)\n",
            params.piano_format.empty() ? "text" : params.piano_format.c_str());
    fprintf(out,
            "             --chords                    [%-7s] chord recognition; prints start/end/chord per span "
            "(btc, arch auto-detected). Weights are CC-BY-NC-SA — needs "
            "--accept-license cc-by-nc-sa-4.0\n",
            params.chords ? "true" : "false");
    fprintf(out, "             --chords-format FMT         [%-7s] chord output format: text or json\n",
            params.chords_format.empty() ? "text" : params.chords_format.c_str());
    fprintf(out,
            "             --tab                       [%-7s] guitar tablature; prints per-frame fret per string "
            "(tabcnn, arch auto-detected). Emission SCORES — displayed frets are a plain argmax with no "
            "playability constraints; use the C ABI for a real decoder. CC BY 4.0, attribution required\n",
            params.tab ? "true" : "false");
    fprintf(out, "             --tab-format FMT            [%-7s] tab output format: text or json\n",
            params.tab_format.empty() ? "text" : params.tab_format.c_str());
    fprintf(out,
            "             --beats                     [%-7s] beat/downbeat tracking; prints time and beat|downbeat "
            "per line (beat-this, arch auto-detected). MIT weights, no DBN\n",
            params.beats ? "true" : "false");
    fprintf(out, "             --beats-format FMT          [%-7s] beat output format: text or json\n",
            params.beats_format.empty() ? "text" : params.beats_format.c_str());
    fprintf(out, "\n");
}

struct whisper_print_user_data {
    const whisper_params* params;

    const std::vector<std::vector<float>>* pcmf32s;
    int progress_prev;
};

static std::string estimate_diarization_speaker(const std::vector<std::vector<float>>& pcmf32s, int64_t t0, int64_t t1,
                                                bool id_only = false) {
    std::string speaker = "";
    const int64_t n_samples = pcmf32s[0].size();

    const int64_t is0 = timestamp_to_sample(t0, n_samples, CRISPASR_SAMPLE_RATE);
    const int64_t is1 = timestamp_to_sample(t1, n_samples, CRISPASR_SAMPLE_RATE);

    double energy0 = 0.0f;
    double energy1 = 0.0f;

    for (int64_t j = is0; j < is1; j++) {
        energy0 += fabs(pcmf32s[0][j]);
        energy1 += fabs(pcmf32s[1][j]);
    }

    if (energy0 > 1.1 * energy1) {
        speaker = "0";
    } else if (energy1 > 1.1 * energy0) {
        speaker = "1";
    } else {
        speaker = "?";
    }

    //printf("is0 = %lld, is1 = %lld, energy0 = %f, energy1 = %f, speaker = %s\n", is0, is1, energy0, energy1, speaker.c_str());

    if (!id_only) {
        speaker.insert(0, "(speaker ");
        speaker.append(")");
    }

    return speaker;
}

static void whisper_print_progress_callback(struct whisper_context* /*ctx*/, struct whisper_state* /*state*/,
                                            int progress, void* user_data) {
    int progress_step = ((whisper_print_user_data*)user_data)->params->progress_step;
    int* progress_prev = &(((whisper_print_user_data*)user_data)->progress_prev);
    if (progress >= *progress_prev + progress_step) {
        *progress_prev += progress_step;
        fprintf(stderr, "%s: progress = %3d%%\n", __func__, progress);
    }
}

static void whisper_print_segment_callback(struct whisper_context* ctx, struct whisper_state* /*state*/, int n_new,
                                           void* user_data) {
    const auto& params = *((whisper_print_user_data*)user_data)->params;
    const auto& pcmf32s = *((whisper_print_user_data*)user_data)->pcmf32s;

    const int n_segments = whisper_full_n_segments(ctx);

    std::string speaker = "";

    int64_t t0 = 0;
    int64_t t1 = 0;

    // print the last n_new segments
    const int s0 = n_segments - n_new;

    if (s0 == 0) {
        printf("\n");
    }

    for (int i = s0; i < n_segments; i++) {
        if (!params.no_timestamps || params.diarize) {
            t0 = whisper_full_get_segment_t0(ctx, i);
            t1 = whisper_full_get_segment_t1(ctx, i);
        }

        if (!params.no_timestamps) {
            printf("[%s --> %s]  ", to_timestamp(t0).c_str(), to_timestamp(t1).c_str());
        }

        if (params.diarize && pcmf32s.size() == 2) {
            speaker = estimate_diarization_speaker(pcmf32s, t0, t1);
        }
        if (params.no_speaker_labels)
            speaker.clear();

        if (params.print_colors) {
            for (int j = 0; j < whisper_full_n_tokens(ctx, i); ++j) {
                if (params.print_special == false) {
                    const whisper_token id = whisper_full_get_token_id(ctx, i, j);
                    if (id >= whisper_token_eot(ctx)) {
                        continue;
                    }
                }

                const char* text = whisper_full_get_token_text(ctx, i, j);
                const float p = whisper_full_get_token_p(ctx, i, j);

                const int n_colors = (int)k_colors.size();
                int raw_col = (int)(std::pow(p, 3) * float(n_colors));
                if (raw_col < 0)
                    raw_col = 0;
                if (raw_col > n_colors - 1)
                    raw_col = n_colors - 1;
                const int col = raw_col;

                printf("%s%s%s%s", speaker.c_str(), k_colors[col].c_str(), text, "\033[0m");
            }
        } else if (params.print_confidence) {
            for (int j = 0; j < whisper_full_n_tokens(ctx, i); ++j) {
                if (params.print_special == false) {
                    const whisper_token id = whisper_full_get_token_id(ctx, i, j);
                    if (id >= whisper_token_eot(ctx)) {
                        continue;
                    }
                }

                const char* text = whisper_full_get_token_text(ctx, i, j);
                const float p = whisper_full_get_token_p(ctx, i, j);

                int style_idx = 2; // High confidence - dim
                if (p < 0.33) {
                    style_idx = 0; // Low confidence - inverse (highlighted)
                } else if (p < 0.66) {
                    style_idx = 1; // Medium confidence - underlined
                }
                printf("%s%s%s%s", speaker.c_str(), k_styles[style_idx].c_str(), text, "\033[0m");
            }
        } else {
            const char* text = whisper_full_get_segment_text(ctx, i);

            printf("%s%s", speaker.c_str(), text);
        }

        if (params.tinydiarize) {
            if (whisper_full_get_segment_speaker_turn_next(ctx, i)) {
                printf("%s", params.tdrz_speaker_turn.c_str());
            }
        }

        // with timestamps or speakers: each segment on new line
        if (!params.no_timestamps || params.diarize) {
            printf("\n");
        }

        fflush(stdout);
    }
}

// Collect whisper segments + tokens into the unified crispasr_segment
// vector. Called once per transcription, before any writer runs.
// Everything the output functions need lives on the vector afterwards so
// the writers are whisper_context-free (except output_json which still
// needs ctx for systeminfo/model metadata).
static std::vector<crispasr_segment> cli_whisper_collect_segments(struct whisper_context* ctx) {
    std::vector<crispasr_segment> out;
    const int n = whisper_full_n_segments(ctx);
    out.reserve(n);
    const whisper_token eot = whisper_token_eot(ctx);
    for (int i = 0; i < n; ++i) {
        crispasr_segment s;
        s.text = whisper_full_get_segment_text(ctx, i);
        s.t0 = whisper_full_get_segment_t0(ctx, i);
        s.t1 = whisper_full_get_segment_t1(ctx, i);
        s.speaker_turn_next = whisper_full_get_segment_speaker_turn_next(ctx, i);

        const int nt = whisper_full_n_tokens(ctx, i);
        s.tokens.reserve(nt);
        for (int j = 0; j < nt; ++j) {
            const auto d = whisper_full_get_token_data(ctx, i, j);
            crispasr_token t;
            t.id = d.id;
            t.text = whisper_token_to_str(ctx, d.id);
            t.confidence = d.p;
            t.t0 = d.t0;
            t.t1 = d.t1;
            t.t_dtw = d.t_dtw;
            t.is_special = (d.id >= eot);
            s.tokens.push_back(std::move(t));
        }
        out.push_back(std::move(s));
    }
    return out;
}

static void output_txt(const std::vector<crispasr_segment>& segs, std::ofstream& fout, const whisper_params& params,
                       const std::vector<std::vector<float>>& pcmf32s) {
    const int n_segments = (int)segs.size();
    for (int i = 0; i < n_segments; ++i) {
        const char* text = segs[i].text.c_str();
        // Prefer the unified segs[i].speaker string when set (e.g. by
        // the pyannote diarize post-step from #107). Fall back to the
        // legacy whisper.cpp stereo-energy estimator only when no
        // upstream speaker label is available and we have stereo input.
        std::string speaker = segs[i].speaker;
        if (speaker.empty() && params.diarize && pcmf32s.size() == 2) {
            const int64_t t0 = segs[i].t0;
            const int64_t t1 = segs[i].t1;
            speaker = estimate_diarization_speaker(pcmf32s, t0, t1);
        }
        if (params.no_speaker_labels)
            speaker.clear();

        fout << speaker << text << "\n";
    }
}

static void output_vtt(const std::vector<crispasr_segment>& segs, std::ofstream& fout, const whisper_params& params,
                       const std::vector<std::vector<float>>& pcmf32s) {
    fout << "WEBVTT\n\n";

    const int n_segments = (int)segs.size();
    for (int i = 0; i < n_segments; ++i) {
        const char* text = segs[i].text.c_str();
        const int64_t t0 = segs[i].t0;
        const int64_t t1 = segs[i].t1;
        // Prefer the unified segs[i].speaker label (e.g. from pyannote
        // post-step #107). Strip the "(speaker N) " wrapper and use a
        // VTT-style <v Speaker N> instead.
        std::string speaker = "";
        if (!segs[i].speaker.empty()) {
            const std::string& s = segs[i].speaker;
            // Convert "(speaker 1) " -> "<v Speaker 1>".
            size_t open = s.find('(');
            size_t close = s.find(')');
            if (open != std::string::npos && close != std::string::npos && close > open) {
                std::string inner = s.substr(open + 1, close - open - 1); // "speaker 1"
                if (!inner.empty()) {
                    inner[0] = (char)std::toupper((unsigned char)inner[0]);
                    speaker = "<v " + inner + ">";
                }
            }
        }
        if (speaker.empty() && params.diarize && pcmf32s.size() == 2) {
            speaker = estimate_diarization_speaker(pcmf32s, t0, t1, true);
            speaker.insert(0, "<v Speaker");
            speaker.append(">");
        }

        fout << to_timestamp(t0) << " --> " << to_timestamp(t1) << "\n";
        fout << speaker << text << "\n\n";
    }
}

static void output_srt(const std::vector<crispasr_segment>& segs, std::ofstream& fout, const whisper_params& params,
                       const std::vector<std::vector<float>>& pcmf32s) {
    const int n_segments = (int)segs.size();
    for (int i = 0; i < n_segments; ++i) {
        const char* text = segs[i].text.c_str();
        const int64_t t0 = segs[i].t0;
        const int64_t t1 = segs[i].t1;
        std::string speaker = segs[i].speaker;
        if (speaker.empty() && params.diarize && pcmf32s.size() == 2) {
            speaker = estimate_diarization_speaker(pcmf32s, t0, t1);
        }
        if (params.no_speaker_labels)
            speaker.clear();

        fout << i + 1 + params.offset_n << "\n";
        fout << to_timestamp(t0, true) << " --> " << to_timestamp(t1, true) << "\n";
        fout << speaker << text << "\n\n";
    }
}

static char* escape_double_quotes_and_backslashes(const char* str) {
    if (str == NULL) {
        return NULL;
    }

    size_t escaped_length = strlen(str) + 1;

    for (size_t i = 0; str[i] != '\0'; i++) {
        if (str[i] == '"' || str[i] == '\\') {
            escaped_length++;
        }
    }

    char* escaped = (char*)calloc(escaped_length, 1); // pre-zeroed
    if (escaped == NULL) {
        return NULL;
    }

    size_t pos = 0;
    for (size_t i = 0; str[i] != '\0'; i++) {
        if (str[i] == '"' || str[i] == '\\') {
            escaped[pos++] = '\\';
        }
        escaped[pos++] = str[i];
    }

    // no need to set zero due to calloc() being used prior

    return escaped;
}

// double quote should be escaped by another double quote. (rfc4180)
static char* escape_double_quotes_in_csv(const char* str) {
    if (str == NULL) {
        return NULL;
    }

    size_t escaped_length = strlen(str) + 1;

    for (size_t i = 0; str[i] != '\0'; i++) {
        if (str[i] == '"') {
            escaped_length++;
        }
    }

    char* escaped = (char*)calloc(escaped_length, 1); // pre-zeroed
    if (escaped == NULL) {
        return NULL;
    }

    size_t pos = 0;
    for (size_t i = 0; str[i] != '\0'; i++) {
        if (str[i] == '"') {
            escaped[pos++] = '"';
        }
        escaped[pos++] = str[i];
    }

    // no need to set zero due to calloc() being used prior

    return escaped;
}

static void output_csv(const std::vector<crispasr_segment>& segs, std::ofstream& fout, const whisper_params& params,
                       const std::vector<std::vector<float>>& pcmf32s) {
    const int n_segments = (int)segs.size();
    fout << "start,end,";
    if (params.diarize && pcmf32s.size() == 2) {
        fout << "speaker,";
    }
    fout << "text\n";

    for (int i = 0; i < n_segments; ++i) {
        const char* text = segs[i].text.c_str();
        const int64_t t0 = segs[i].t0;
        const int64_t t1 = segs[i].t1;
        char* text_escaped = escape_double_quotes_in_csv(text);

        //need to multiply times returned from whisper_full_get_segment_t{0,1}() by 10 to get milliseconds.
        fout << 10 * t0 << "," << 10 * t1 << ",";
        if (params.diarize && pcmf32s.size() == 2) {
            fout << estimate_diarization_speaker(pcmf32s, t0, t1, true) << ",";
        }
        fout << "\"" << text_escaped << "\"\n";
    }
}

static void output_score(const std::vector<crispasr_segment>& segs, std::ofstream& fout,
                         const whisper_params& /*params*/, std::vector<std::vector<float>> /*pcmf32s*/) {
    const int n_segments = (int)segs.size();
    // fprintf(stderr,"segments: %d\n",n_segments);
    for (int i = 0; i < n_segments; ++i) {
        const int n_tokens = (int)segs[i].tokens.size();
        // fprintf(stderr,"tokens: %d\n",n_tokens);
        for (int j = 0; j < n_tokens; j++) {
            const char* token = segs[i].tokens[j].text.c_str();
            const float probability = segs[i].tokens[j].confidence;
            fout << token << '\t' << probability << std::endl;
            // fprintf(stderr,"token: %s %f\n",token,probability);
        }
    }
}

static void output_json(const std::vector<crispasr_segment>& segs, std::ofstream& fout, const whisper_params& params,
                        const std::vector<std::vector<float>>& pcmf32s, struct whisper_context* ctx) {
    const bool full = params.output_jsn_full;
    int indent = 0;

    auto doindent = [&]() {
        for (int i = 0; i < indent; i++)
            fout << "\t";
    };

    auto start_arr = [&](const char* name) {
        doindent();
        fout << "\"" << name << "\": [\n";
        indent++;
    };

    auto end_arr = [&](bool end) {
        indent--;
        doindent();
        fout << (end ? "]\n" : "],\n");
    };

    auto start_obj = [&](const char* name) {
        doindent();
        if (name) {
            fout << "\"" << name << "\": {\n";
        } else {
            fout << "{\n";
        }
        indent++;
    };

    auto end_obj = [&](bool end) {
        indent--;
        doindent();
        fout << (end ? "}\n" : "},\n");
    };

    auto start_value = [&](const char* name) {
        doindent();
        fout << "\"" << name << "\": ";
    };

    auto value_s = [&](const char* name, const char* val, bool end) {
        start_value(name);
        char* val_escaped = escape_double_quotes_and_backslashes(val);
        fout << "\"" << val_escaped << (end ? "\"\n" : "\",\n");
        free(val_escaped);
    };

    auto end_value = [&](bool end) { fout << (end ? "\n" : ",\n"); };

    auto value_i = [&](const char* name, const int64_t val, bool end) {
        start_value(name);
        fout << val;
        end_value(end);
    };

    auto value_f = [&](const char* name, const float val, bool end) {
        start_value(name);
        fout << val;
        end_value(end);
    };

    auto value_b = [&](const char* name, const bool val, bool end) {
        start_value(name);
        fout << (val ? "true" : "false");
        end_value(end);
    };

    auto times_o = [&](int64_t t0, int64_t t1, bool end) {
        start_obj("timestamps");
        value_s("from", to_timestamp(t0, true).c_str(), false);
        value_s("to", to_timestamp(t1, true).c_str(), true);
        end_obj(false);
        start_obj("offsets");
        value_i("from", t0 * 10, false);
        value_i("to", t1 * 10, true);
        end_obj(end);
    };

    start_obj(nullptr);
    value_s("systeminfo", whisper_print_system_info(), false);
    start_obj("model");
    value_s("type", whisper_model_type_readable(ctx), false);
    value_b("multilingual", whisper_is_multilingual(ctx), false);
    value_i("vocab", whisper_model_n_vocab(ctx), false);
    start_obj("audio");
    value_i("ctx", whisper_model_n_audio_ctx(ctx), false);
    value_i("state", whisper_model_n_audio_state(ctx), false);
    value_i("head", whisper_model_n_audio_head(ctx), false);
    value_i("layer", whisper_model_n_audio_layer(ctx), true);
    end_obj(false);
    start_obj("text");
    value_i("ctx", whisper_model_n_text_ctx(ctx), false);
    value_i("state", whisper_model_n_text_state(ctx), false);
    value_i("head", whisper_model_n_text_head(ctx), false);
    value_i("layer", whisper_model_n_text_layer(ctx), true);
    end_obj(false);
    value_i("mels", whisper_model_n_mels(ctx), false);
    value_i("ftype", whisper_model_ftype(ctx), true);
    end_obj(false);
    start_obj("params");
    value_s("model", params.model.c_str(), false);
    value_s("language", params.language.c_str(), false);
    value_b("translate", params.translate, true);
    end_obj(false);
    start_obj("result");
    value_s("language", whisper_lang_str(whisper_full_lang_id(ctx)), true);
    end_obj(false);
    start_arr("transcription");

    const int n_segments = (int)segs.size();
    for (int i = 0; i < n_segments; ++i) {
        const char* text = segs[i].text.c_str();

        const int64_t t0 = segs[i].t0;
        const int64_t t1 = segs[i].t1;

        // Multi-task ASR metadata (SenseVoice and similar). Emit any
        // non-empty fields right after `text`. Each one is a flat string
        // sibling: language / audio_event / itn_flag. No `emotion` key —
        // CrispASR does not surface voice-based emotion inference at all
        // (EU AI Act Art. 5(1)(f) / Annex III(1)(c); docs/eu-ai-act.md).
        const bool has_lang = !segs[i].lang_id.empty();
        const bool has_evt = !segs[i].audio_event.empty();
        const bool has_itn = !segs[i].itn_flag.empty();
        const bool has_meta = has_lang || has_evt || has_itn;

        start_obj(nullptr);
        times_o(t0, t1, false);
        value_s("text", text, !has_meta && !params.diarize && !params.tinydiarize && !full);

        if (has_meta) {
            const bool meta_is_last = !full && !params.diarize && !params.tinydiarize;
            int remaining = (int)has_lang + (int)has_evt + (int)has_itn;
            auto emit = [&](const char* name, const std::string& v, bool present) {
                if (!present)
                    return;
                --remaining;
                value_s(name, v.c_str(), remaining == 0 && meta_is_last);
            };
            emit("language", segs[i].lang_id, has_lang);
            emit("audio_event", segs[i].audio_event, has_evt);
            emit("itn_flag", segs[i].itn_flag, has_itn);
        }

        if (full) {
            start_arr("tokens");
            const int n = (int)segs[i].tokens.size();
            for (int j = 0; j < n; ++j) {
                const auto& token = segs[i].tokens[j];
                start_obj(nullptr);
                value_s("text", token.text.c_str(), false);
                if (token.t0 > -1 && token.t1 > -1) {
                    // If we have per-token timestamps, write them out
                    times_o(token.t0, token.t1, false);
                }
                value_i("id", token.id, false);
                value_f("p", token.confidence, false);
                value_f("t_dtw", token.t_dtw, true);
                end_obj(j == (n - 1));
            }
            end_arr(!params.diarize && !params.tinydiarize);
        }

        if (params.diarize) {
            // Prefer the unified segs[i].speaker (pyannote / energy / etc.
            // post-step #107). Strip the historical "(speaker N) "
            // wrapper down to just "N" for clean JSON; if the wrapper
            // isn't present, pass the string through. Fall back to the
            // legacy stereo-energy estimator only when no upstream
            // label is available AND we have stereo input.
            std::string label;
            const std::string& s = segs[i].speaker;
            if (!s.empty()) {
                size_t open = s.find('(');
                size_t close = s.find(')');
                if (open != std::string::npos && close != std::string::npos && close > open) {
                    // "(speaker 1) " -> "1"
                    std::string inner = s.substr(open + 1, close - open - 1);
                    const std::string prefix = "speaker ";
                    if (inner.size() > prefix.size() && inner.compare(0, prefix.size(), prefix) == 0) {
                        label = inner.substr(prefix.size());
                    } else {
                        label = inner;
                    }
                } else {
                    label = s;
                }
            } else if (pcmf32s.size() == 2) {
                label = estimate_diarization_speaker(pcmf32s, t0, t1, true);
            }
            if (!label.empty())
                value_s("speaker", label.c_str(), true);
        }

        if (params.tinydiarize) {
            value_b("speaker_turn_next", segs[i].speaker_turn_next, true);
        }
        end_obj(i == (n_segments - 1));
    }

    end_arr(true);
    end_obj(true);
}

// karaoke video generation
// outputs a bash script that uses ffmpeg to generate a video with the subtitles
// TODO: font parameter adjustments
static bool output_wts(const std::vector<crispasr_segment>& segs, std::ofstream& fout, const whisper_params& params,
                       const std::vector<std::vector<float>>& pcmf32s, const char* fname_inp, float t_sec,
                       const char* fname_out) {
    static const char* font = params.font_path.c_str();

    std::ifstream fin(font);
    if (!fin.is_open()) {
        fprintf(stderr, "%s: font not found at '%s', please specify a monospace font with -fp\n", __func__, font);
        return false;
    }

    fout << "#!/bin/bash" << "\n";
    fout << "\n";

    fout << "ffmpeg -i " << fname_inp << " -f lavfi -i color=size=1200x120:duration=" << t_sec
         << ":rate=25:color=black -vf \"";

    for (int i = 0; i < (int)segs.size(); i++) {
        const int64_t t0 = segs[i].t0;
        const int64_t t1 = segs[i].t1;

        const int n = (int)segs[i].tokens.size();

        const std::vector<crispasr_token>& tokens = segs[i].tokens;

        if (i > 0) {
            fout << ",";
        }

        // background text
        fout << "drawtext=fontfile='" << font
             << "':fontsize=24:fontcolor=gray:x=(w-text_w)/2:y=h/2:text='':enable='between(t," << t0 / 100.0 << ","
             << t0 / 100.0 << ")'";

        bool is_first = true;
        std::string speaker = "";

        if (params.diarize && pcmf32s.size() == 2) {
            speaker = estimate_diarization_speaker(pcmf32s, t0, t1);
        }

        for (int j = 0; j < n; ++j) {
            const auto& token = tokens[j];

            if (tokens[j].is_special) {
                continue;
            }

            std::string txt_bg = "";
            std::string txt_fg = ""; // highlight token
            std::string txt_ul = ""; // underline

            if (params.diarize && pcmf32s.size() == 2) {
                txt_bg = speaker;
                txt_fg = speaker;
                txt_ul = "\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ ";
            }

            txt_bg.append("> ");
            txt_fg.append("> ");
            txt_ul.append("\\ \\ ");

            {
                for (int k = 0; k < n; ++k) {
                    const auto& token2 = tokens[k];

                    if (tokens[k].is_special) {
                        continue;
                    }

                    const std::string& txt = token2.text;

                    txt_bg += txt;

                    if (k == j) {
                        for (int l = 0; l < (int)txt.size(); ++l) {
                            txt_fg += txt[l];
                            txt_ul += "_";
                        }
                        txt_fg += "|";
                    } else {
                        for (int l = 0; l < (int)txt.size(); ++l) {
                            txt_fg += "\\ ";
                            txt_ul += "\\ ";
                        }
                    }
                }

                ::replace_all(txt_bg, "'", "\u2019");
                ::replace_all(txt_bg, "\"", "\\\"");
                ::replace_all(txt_fg, "'", "\u2019");
                ::replace_all(txt_fg, "\"", "\\\"");
            }

            if (is_first) {
                // background text
                fout << ",drawtext=fontfile='" << font << "':fontsize=24:fontcolor=gray:x=(w-text_w)/2:y=h/2:text='"
                     << txt_bg << "':enable='between(t," << t0 / 100.0 << "," << t1 / 100.0 << ")'";
                is_first = false;
            }

            // foreground text
            fout << ",drawtext=fontfile='" << font << "':fontsize=24:fontcolor=lightgreen:x=(w-text_w)/2+8:y=h/2:text='"
                 << txt_fg << "':enable='between(t," << token.t0 / 100.0 << "," << token.t1 / 100.0 << ")'";

            // underline
            fout << ",drawtext=fontfile='" << font
                 << "':fontsize=24:fontcolor=lightgreen:x=(w-text_w)/2+8:y=h/2+16:text='" << txt_ul
                 << "':enable='between(t," << token.t0 / 100.0 << "," << token.t1 / 100.0 << ")'";
        }
    }

    fout << "\" -c:v libx264 -pix_fmt yuv420p -y " << fname_inp << ".mp4" << "\n";

    fout << "\n\n";
    fout << "echo \"Your video has been saved to " << fname_inp << ".mp4\"" << "\n";
    fout << "\n";
    fout << "echo \"  ffplay " << fname_inp << ".mp4\"\n";
    fout << "\n";

    fout.close();

    fprintf(stderr, "# %s: run 'source %s' to generate karaoke video\n", __func__, fname_out);

    return true;
}

static void output_lrc(const std::vector<crispasr_segment>& segs, std::ofstream& fout, const whisper_params& params,
                       const std::vector<std::vector<float>>& pcmf32s) {
    fout << "[by:crispasr]\n";

    const int n_segments = (int)segs.size();
    for (int i = 0; i < n_segments; ++i) {
        const char* text = segs[i].text.c_str();
        const int64_t t = segs[i].t0;

        int64_t msec = t * 10;
        int64_t min = msec / (1000 * 60);
        msec = msec - min * (1000 * 60);
        int64_t sec = msec / 1000;
        msec = msec - sec * 1000;

        char buf[16];
        snprintf(buf, sizeof(buf), "%02d:%02d.%02d", (int)min, (int)sec, (int)(msec / 10));
        std::string timestamp_lrc = std::string(buf);
        std::string speaker = "";

        if (params.diarize && pcmf32s.size() == 2) {
            const int64_t t0 = segs[i].t0;
            const int64_t t1 = segs[i].t1;
            speaker = estimate_diarization_speaker(pcmf32s, t0, t1);
        }

        fout << '[' << timestamp_lrc << ']' << speaker << text << "\n";
    }
}


static void cb_log_disable(enum ggml_log_level, const char*, void*) {}

// --language is validated against whisper's table only when whisper is what
// will actually run. The table has 100 entries; other backends legitimately use
// codes outside it (omnivoice alone takes fil/nan/arb/pes), so applying it to
// every backend would reject valid input — which is why this is gated on the
// effective backend rather than hoisted unconditionally.
static bool crispasr_validate_whisper_language(int argc, char** argv, const whisper_params& params) {
    if (params.language == "auto")
        return true;
    if (whisper_lang_id(params.language.c_str()) != -1)
        return true;
    fprintf(stderr, "error: unknown language '%s'\n", params.language.c_str());
    whisper_print_usage(argc, argv, params, stderr);
    return false;
}

// True when the run will end up on whisper — either the legacy native path or
// the unified wrapper. `--backend` empty means whisper by default (`-m auto`
// downloads a whisper model), so both spellings resolve here.
static bool crispasr_effective_backend_is_whisper(const whisper_params& params) {
    return params.backend.empty() || params.backend == "whisper";
}

int main(int argc, char** argv) {
#if defined(_WIN32)
    // Set the console output code page to UTF-8, while command line arguments
    // are still encoded in the system's code page. In this way, we can print
    // non-ASCII characters to the console, and access files with non-ASCII paths.
    SetConsoleOutputCP(CP_UTF8);
    // Get the true Unicode command line and convert to UTF-8.
    // This bypasses CP_ACP entirely — works on any locale (GBK, Shift-JIS, etc.).
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    std::vector<std::string> _argv_utf8;
    std::vector<char*> _argv_ptr;
    if (wargv && wargc > 0) {
        _argv_utf8.reserve((size_t)wargc);
        _argv_ptr.reserve((size_t)wargc);
        for (int ai = 0; ai < wargc; ai++) {
            int ulen = WideCharToMultiByte(CP_UTF8, 0, wargv[ai], -1, nullptr, 0, nullptr, nullptr);
            if (ulen > 1) {
                _argv_utf8.emplace_back((size_t)(ulen - 1), '\0');
                WideCharToMultiByte(CP_UTF8, 0, wargv[ai], -1, &_argv_utf8.back()[0], ulen, nullptr, nullptr);
            } else {
                _argv_utf8.emplace_back();
            }
            _argv_ptr.push_back(&_argv_utf8.back()[0]);
        }
        LocalFree(wargv);
        argc = wargc;
        argv = _argv_ptr.data();
    }
#endif

    whisper_params params;

    // If the only argument starts with "@", read arguments line-by-line
    // from the given file.
    std::vector<std::string> vec_args;
    std::vector<char*> vec_argv; // hoisted: must outlive argv usage below
    if (argc == 2 && argv != nullptr && argv[1] != nullptr && argv[1][0] == '@') {
        // Save the name of the executable.
        vec_args.push_back(argv[0]);

        // Open the response file.
        char const* rspfile = argv[1] + sizeof(char);
        std::ifstream fin(rspfile);
        if (fin.is_open() == false) {
            fprintf(stderr, "error: response file '%s' not found\n", rspfile);
            return 1;
        }

        // Read the entire response file.
        std::string line;
        while (std::getline(fin, line)) {
            vec_args.push_back(line);
        }

        // Use the contents of the response file as the command-line arguments.
        argc = static_cast<int>(vec_args.size());
        vec_argv.resize(argc);
        for (int i = 0; i < argc; ++i) {
            vec_argv[i] = const_cast<char*>(vec_args[i].c_str());
        }
        argv = vec_argv.data();
    }

    if (whisper_params_parse(argc, argv, params) == false) {
        whisper_print_usage(argc, argv, params, stderr);
        return 1;
    }
    crispasr_output_set_speaker_labels(!params.no_speaker_labels);
    if (!params.ultra_head.empty() && !params.align_only) {
        fprintf(stderr, "crispasr: --ultra-head requires --align-only\n");
        return 1;
    }

    // Argument validation belongs before dispatch. This check used to sit after
    // every crispasr_run_backend() early return, so it only ever ran on the
    // legacy whisper path — `crispasr --diarize --tinydiarize` was accepted
    // silently and exited 0. The pair is contradictory for every backend, so it
    // is checked unconditionally and as early as possible.
    //
    // --language canNOT be validated here: params.backend is not resolved yet
    // (GGUF auto-detection runs further down), so an empty --backend does not
    // yet mean whisper. That check lives at the dispatch site below, once the
    // effective backend is known.
    if (params.diarize && params.tinydiarize) {
        fprintf(stderr, "error: cannot use both --diarize and --tinydiarize\n");
        whisper_print_usage(argc, argv, params, stderr);
        return 1;
    }

    // Always emit a one-line banner unless --no-prints. Cheap insurance:
    // any user log starts with the exact build identifier, so triage
    // doesn't have to ask "which tag did you pull?" (#31).
    if (!params.no_prints) {
        crispasr_print_short_banner(stderr);
    }

    // --verbose: dump the full build info + env + device list before we
    // touch the model. The CUDA enumeration in crispasr_print_devices()
    // logs through GGML_LOG_ERROR on driver/runtime mismatch, so users
    // hitting #31 get a complete capture in the same log block.
    if (params.verbose) {
        crispasr_print_full_diagnostics(stderr);
    }

    // #380 (and #261/#374 before it): if this binary's ggml kernels emit
    // instructions the host CPU lacks (e.g. the AVX2+FMA release zip on a
    // pre-2013 CPU), the first compute op dies with an illegal-instruction
    // fault that Windows swallows — the user sees the banner and then
    // nothing. Fail fast with the actual fix instead. Every backend runs
    // some ops on the CPU backend even in GPU mode, so there is no safe way
    // to continue; CRISPASR_IGNORE_CPU_ISA=1 overrides for experts.
    {
        const crispasr_cpu_isa::IsaCheck isa = crispasr_cpu_isa::check();
        if (isa.checked && !isa.ok) {
            const char* ov = getenv("CRISPASR_IGNORE_CPU_ISA");
            fprintf(stderr,
                    "error: this build was compiled for %s, but this CPU lacks: %s (%s).\n"
                    "       Running it would crash with an illegal instruction at the first\n"
                    "       compute step. Use the '-legacy' release artifact instead (e.g.\n"
                    "       crispasr-windows-x86_64-cpu-legacy.zip — generic x86-64 baseline\n"
                    "       for CPUs without AVX2/FMA), or build from source on this machine.\n",
                    isa.required.c_str(), isa.missing.c_str(), isa.host_note.c_str());
            if (!(ov && ov[0] == '1')) {
                return 1;
            }
            fprintf(stderr, "warning: CRISPASR_IGNORE_CPU_ISA=1 set — continuing anyway.\n");
        }
    }

    // Issue #405 — the case the #380 check above cannot see: in a
    // GGML_BACKEND_DL package the CPU backend is a dlopen'd module with an ISA
    // gate of its own (ggml_backend_score()), and on a host below every shipped
    // variant's floor NONE of them registers. has_feature() then reports no
    // features, isa.checked stays false, and the process used to run on until
    // the first null-backend deref aborted it (GGML_ASSERT(backend) /
    // GGML_ASSERT(device) — the two #405 stacks). Probe the CPU backend once,
    // up front, and fail with the actual story instead. In non-DL builds the
    // probe is ggml_backend_cpu_init() and never fails.
    {
        ggml_backend_t cpu_probe = core_cpu_backend::init();
        if (!cpu_probe) {
            fprintf(stderr, "error: no CPU ggml backend could be initialised (see the message above).\n"
                            "       Nothing can run without one — even GPU inference stages audio and\n"
                            "       falls back per-op on the CPU backend. Use the '-cpu-legacy' release\n"
                            "       artifact for this machine, or build from source.\n");
            return 1;
        }
        ggml_backend_free(cpu_probe);
    }

    if (params.use_gpu) {
        if (params.gpu_backend != "cpu") {
            ggml_backend_load_all();
            // #606: say why a shipped GPU plugin did not load instead of
            // silently running on the CPU.
            crispasr_report_unloaded_gpu_plugins(stderr, /*compact=*/true);
        }
        // Issue #214 — propagate --gpu-backend preference so every
        // backend's init picks the right GPU device instead of the
        // highest-priority one (CUDA over Vulkan). "cpu" is propagated
        // too: crispasr_init_gpu_backend() short-circuits on it, where it
        // previously fell through to ggml_backend_init_best() — i.e. the
        // statically-linked Metal backend, which load_all-skipping alone
        // never prevented.
        // Some backends link into the executable, while Whisper may live in
        // a separate DLL. Give both the same filter and visible index (#663).
        const int pin = crispasr_gpu_pref::cli_device();
        if (!params.gpu_backend.empty() || pin >= 0) {
            crispasr_set_gpu_backend_pref(params.gpu_backend.c_str());
            crispasr_apply_cli_gpu_pref(params.gpu_backend.c_str(), pin);
        }
    }

    // #560: --detect-language is an exit action, including when -m names an
    // invalid or absent ASR model. Route before --hf-repo and model dispatch so
    // only the selected LID provider may resolve/load a model.
    if (params.detect_language && !params.server && !params.dry_run_resolve)
        return crispasr_run_lid_only(params);

    // Issue #128 — resolve --hf-repo / --hf-file early, before any
    // model-path interpretation downstream. Synthesise the HF resolve
    // URL, fetch via the existing cache, then rewrite params.model
    // to the cached path so the rest of the pipeline treats it as a
    // local file.
    if (!params.hf_repo.empty()) {
        std::string file = params.hf_file;
        if (file.empty()) {
            // The -m value is the second source of truth for the
            // filename (matches llama-server's `--hf-repo R --model
            // -m F` shape). If -m is "auto"/"default"/empty we have
            // no filename to use — fail loudly.
            if (!params.model.empty() && !is_auto_model_arg(params.model)) {
                const auto sep = params.model.find_last_of('/');
                file = sep == std::string::npos ? params.model : params.model.substr(sep + 1);
            }
        }
        if (file.empty()) {
            fprintf(stderr,
                    "error: --hf-repo '%s' needs a filename: either pass "
                    "--hf-file FILE or -m FILE, or use the shorthand "
                    "--hf-repo OWNER/REPO:FILE\n",
                    params.hf_repo.c_str());
            return 2;
        }
        const std::string url = "https://huggingface.co/" + params.hf_repo + "/resolve/main/" + file;
        const std::string label = "hf-repo[" + params.hf_repo + "]";
        const std::string cached =
            crispasr_cache::ensure_cached_file(file, url, params.no_prints, label.c_str(), params.cache_dir);
        if (cached.empty()) {
            fprintf(stderr, "error: --hf-repo fetch failed for %s/%s\n", params.hf_repo.c_str(), file.c_str());
            return 1;
        }
        params.model = cached;
    }

    // remove non-existent files
    for (auto it = params.fname_inp.begin(); it != params.fname_inp.end();) {
        const auto fname_inp = it->c_str();

        if (*it != "-" && !is_file_exist(fname_inp)) {
            fprintf(stderr, "error: input file not found '%s'\n", fname_inp);
            it = params.fname_inp.erase(it);
            continue;
        }

        it++;
    }

    // Server mode: keep model loaded, accept HTTP requests
    if (params.server) {
        return crispasr_run_server(params, params.server_host, params.server_port);
    }

    if (params.dry_run_resolve) {
        std::string backend_name = params.backend == "auto" ? "" : params.backend;
        if (backend_name.empty() && is_auto_model_arg(params.model)) {
            backend_name = "whisper";
        } else if (backend_name.empty() && !is_auto_model_arg(params.model)) {
            backend_name = crispasr_detect_backend_from_gguf(params.model);
        }

        const CrispasrResolvePreview model_preview = crispasr_preview_model_cli(
            params.model, backend_name, params.cache_dir, params.model_quant, params.dry_run_ignore_cache);
        print_resolve_preview("model", model_preview);

        bool ok = !model_preview.unresolved;
        if (!backend_name.empty()) {
            CrispasrRegistryEntry entry;
            if (crispasr_registry_lookup(backend_name, entry, params.tts_codec_quant) &&
                !entry.companion_filename.empty()) {
                const std::string codec_arg =
                    params.tts_codec_model.empty() ? entry.companion_filename : params.tts_codec_model;
                const CrispasrResolvePreview companion_preview = crispasr_preview_model_cli(
                    codec_arg, backend_name, params.cache_dir, params.tts_codec_quant, params.dry_run_ignore_cache);
                print_resolve_preview("companion", companion_preview);
                ok = ok && !companion_preview.unresolved;
            }
        }
        return ok ? 0 : 1;
    }

    // --detect-watermark is a standalone verb that doesn't need any model
    // or input files — route directly to the backend (which handles it
    // and exits before any model resolution).
    if (!params.detect_watermark_file.empty()) {
        return crispasr_run_backend(params);
    }

    // --print-speaker-identity is the same shape: it inspects a FILE, not a
    // session, so it must be routed before the "no input files" guard below.
    // Missing this is why the verb returned 2 the first time it was run.
    if (!params.print_speaker_identity_file.empty()) {
        return crispasr_run_backend(params);
    }

    // Issue #217: --align-only is a standalone verb that needs only an aligner
    // model + audio + text — no ASR backend.
    if (params.align_only) {
        return crispasr_run_backend(params);
    }

    // §248: --separate is a standalone source-separation verb. Route straight to
    // the dispatcher (crispasr_run_separate) before any ASR backend detection —
    // the separation model is not a transcribe backend and must not be loaded as
    // whisper.
    if (params.separate) {
        return crispasr_run_backend(params);
    }

    // --turns needs the audio and the VAD model only.
    if (params.turns && !params.server) {
        if (params.fname_inp.empty()) {
            fprintf(stderr, "crispasr: error: --turns needs an audio file (-f)\n");
            return 2;
        }
        return crispasr_run_turns(params);
    }

    // --pitch is a standalone pitch-estimation verb, same shape as --separate:
    // audio in, pitch frames out. Route before any ASR backend detection.
    if (params.pitch) {
        return crispasr_run_backend(params);
    }

    // --chords is a standalone chord-recognition verb, same shape as --pitch:
    // audio in, a chord timeline out. Route before any ASR backend detection —
    // otherwise the BTC GGUF is handed to whisper_model_load, which rejects it
    // as "invalid model data (bad magic)".
    if (params.chords) {
        return crispasr_run_backend(params);
    }

    // --piano is a standalone piano-transcription verb, same shape as --chords:
    // audio in, note events out. Route before any ASR backend detection —
    // otherwise the piano GGUF is handed to whisper_model_load, which rejects
    // it as "invalid model data (bad magic)".
    if (params.piano) {
        return crispasr_run_backend(params);
    }

    // --beats is a standalone beat-tracking verb, same shape as --chords:
    // audio in, a beat/downbeat grid out. Route before any ASR backend
    // detection — otherwise the beat-this GGUF is handed to
    // whisper_model_load, which rejects it as "invalid model data (bad magic)".
    if (params.beats) {
        return crispasr_run_backend(params);
    }

    // `--text` through a translation LLM (--translate-model hy-mt2 / hy-mt3 /
    // index-translate / plamo-3-translate, or --translate-backend llm): no
    // recogniser model, so route before any ASR backend detection.
    if (!params.text_input.empty() && (crispasr_translate_llm::is_registry_name(params.translate_model) ||
                                       params.translate_backend == "llm" || params.translate_backend == "chat")) {
        return crispasr_run_backend(params);
    }

    if (params.fname_inp.empty() && !params.stream && params.tts_text.empty() && params.text_input.empty() &&
        !params.make_ref && !params.align) {
        fprintf(stderr, "error: no input files specified\n");
        whisper_print_usage(argc, argv, params, stderr);
        return 2;
    }

    // Speaker enrollment: extract TitaNet embedding from audio, save to DB, exit.
    // This is a standalone operation that doesn't need any ASR backend.
    if (!params.enroll_speaker.empty() && !params.fname_inp.empty()) {
        // Enrollment needs: audio → TitaNet → speaker_db_enroll → exit
        // Route through the unified dispatch which has the enrollment code.
        if (params.backend.empty())
            params.backend = "whisper"; // any backend, enrollment exits before init
        const int rc = crispasr_run_backend(params);
        return rc;
    }

    // Issue #712: sequential multi-model ROVER ensemble runs inside
    // crispasr_run_backend() so single-model CLI paths remain 100% unchanged
    // when --ensemble-models is not set.
    if (!params.ensemble_models.empty()) {
        return crispasr_run_backend(params);
    }

    // Issue #227: --vad-export is a standalone verb that only needs audio +
    // Silero VAD — no ASR model required. Route to crispasr_run_backend()
    // which handles the short circuit before backend init.
    if (!params.vad_export_file.empty() && !params.fname_inp.empty()) {
        if (params.backend.empty())
            params.backend = "whisper"; // any backend name, export exits before init
        return crispasr_run_backend(params);
    }

    // crispasr backend dispatch ---------------------------------------------
    // Route through the unified dispatch layer (crispasr_run_backend) when:
    //   1. --backend is set explicitly (including --backend whisper, which
    //      opts into the reduced-feature unified whisper wrapper);
    //   2. -m auto / -m default requests an auto-download;
    //   3. GGUF metadata auto-identifies a non-whisper architecture.
    // Otherwise (empty --backend, non-auto model, .bin file, or GGUF that
    // says "whisper"), fall through to the historical whisper code path
    // below so the byte-identical default stays intact — it still has
    // access to whisper-only features like -owts, full-JSON DTW tokens,
    // grammar, n_processors, whisper-internal VAD and stereo diarize.
    {
        const bool explicit_backend = !params.backend.empty();
        const bool model_is_auto = is_auto_model_arg(params.model);

        // #551: do not fall through to legacy Whisper or a forced incompatible
        // loader when a known unsupported GGUF yields an empty detector result.
        if (!model_is_auto && core_parakeet_gguf::reject_external_file(params.model.c_str()))
            return 11;

        bool auto_detected_non_whisper = false;
        if (!explicit_backend && !model_is_auto) {
            const std::string detected = crispasr_detect_backend_from_gguf(params.model);
            if (!detected.empty() && detected != "whisper") {
                if (!params.no_prints) {
                    fprintf(stderr, "crispasr: auto-detected backend '%s' from '%s'\n", detected.c_str(),
                            params.model.c_str());
                }
                params.backend = detected;
                auto_detected_non_whisper = true;
            }
        }

        // --vad-import is implemented in crispasr_run.cpp's process_one_input,
        // which the LEGACY whisper path below never reaches. Without this the
        // flag was accepted and silently did nothing: `--vad-import
        // /nonexistent.json` returned 0 and transcribed normally, so the whole
        // point of #227 (pay VAD once, reuse across models) was a no-op in the
        // most ordinary invocation. Route those runs through the dispatch.
        // #311: any strict-pipeline requirement must route through the unified
        // dispatch (crispasr_run.cpp), where the VAD/aligner/punc enforcement
        // lives — the legacy whisper path below does not run it, so a strict
        // flag there would be a silent no-op (exactly the trap #311 fixes).
        const bool strict_requested = params.strict_pipeline || params.require_vad || params.require_word_timestamps ||
                                      params.require_punctuation;
        // A translator behind the recogniser (`--translate-model` on a file)
        // is the dispatch's segment translation; the legacy path has none.
        const bool translate_requested = !params.translate_model.empty() || !params.translate_backend.empty();
        if (explicit_backend || model_is_auto || auto_detected_non_whisper || params.stream ||
            crispasr_vad_is_euphon(params) || !params.tts_text.empty() || !params.vad_import_file.empty() ||
            strict_requested || translate_requested) {
            // params.backend is resolved by this point (auto-detection above
            // has run), so "empty or whisper" now genuinely means whisper and
            // its 100-entry table is the right authority. Without this, every
            // dispatched run skipped language validation entirely — `-l zz`
            // transcribed happily and exited 0.
            if (crispasr_effective_backend_is_whisper(params) &&
                !crispasr_validate_whisper_language(argc, argv, params))
                return 1;
            const int rc = crispasr_run_backend(params);
#if defined(_WIN32)
            // Bypass global C++ destructors (ggml Vulkan device teardown can
            // stall indefinitely on Windows when the GPU is idle post-inference).
            std::fflush(stdout);
            std::fflush(stderr);
            _Exit(rc);
#else
            return rc;
#endif
        }
    }
    // -----------------------------------------------------------------------

    // The legacy whisper-native path below (issue #266) has never wired up
    // named speaker identification: it predates crispasr_apply_global_speaker_stages()
    // and does not run the post-merge cluster-matching stage the unified
    // dispatcher (crispasr_run_backend / crispasr_run.cpp) uses. Warn once so
    // --speaker-db doesn't silently do nothing.
    if (!params.speaker_db.empty()) {
        static bool warned_legacy_speaker_db = false;
        if (!warned_legacy_speaker_db) {
            warned_legacy_speaker_db = true;
            fprintf(stderr, "crispasr: warning: --speaker-db is ignored on the legacy whisper path "
                            "(no --backend given). Named speaker identification is only supported via "
                            "the unified backend dispatch — pass --backend whisper (or any other "
                            "backend) to use --speaker-db.\n");
        }
    }

    if (!crispasr_validate_whisper_language(argc, argv, params))
        exit(1);


    if (params.no_prints) {
        whisper_log_set(cb_log_disable, NULL);
    }

    // whisper init
    struct whisper_context_params cparams = whisper_context_default_params();

    cparams.use_gpu = params.use_gpu;
    cparams.gpu_device = params.gpu_device;
    cparams.flash_attn = params.flash_attn;

    if (!params.dtw.empty()) {
        cparams.dtw_token_timestamps = true;
        cparams.dtw_aheads_preset = CRISPASR_AHEADS_NONE;

        if (params.dtw == "tiny")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_TINY;
        if (params.dtw == "tiny.en")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_TINY_EN;
        if (params.dtw == "base")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_BASE;
        if (params.dtw == "base.en")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_BASE_EN;
        if (params.dtw == "small")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_SMALL;
        if (params.dtw == "small.en")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_SMALL_EN;
        if (params.dtw == "medium")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_MEDIUM;
        if (params.dtw == "medium.en")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_MEDIUM_EN;
        if (params.dtw == "large.v1")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_LARGE_V1;
        if (params.dtw == "large.v2")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_LARGE_V2;
        if (params.dtw == "large.v3")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_LARGE_V3;
        if (params.dtw == "large.v3.turbo")
            cparams.dtw_aheads_preset = CRISPASR_AHEADS_LARGE_V3_TURBO;

        if (cparams.dtw_aheads_preset == CRISPASR_AHEADS_NONE) {
            fprintf(stderr, "error: unknown DTW preset '%s'\n", params.dtw.c_str());
            return 3;
        }
    }

    struct whisper_context* ctx = whisper_init_from_file_with_params(params.model.c_str(), cparams);

    if (ctx == nullptr) {
        fprintf(stderr, "error: failed to initialize whisper context\n");
        return 3;
    }

    // initialize openvino encoder. this has no effect on crispasr builds that don't have OpenVINO configured
    whisper_ctx_init_openvino_encoder(ctx, nullptr, params.openvino_encode_device.c_str(), nullptr);

    if (!params.grammar.empty()) {
        auto& grammar = params.grammar_parsed;
        if (is_file_exist(params.grammar.c_str())) {
            // read grammar from file
            std::ifstream ifs(params.grammar.c_str());
            const std::string txt =
                std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            grammar = grammar_parser::parse(txt.c_str());
        } else {
            // read grammar from string
            grammar = grammar_parser::parse(params.grammar.c_str());
        }

        // will be empty (default) if there are parse errors
        if (grammar.rules.empty()) {
            fprintf(stderr, "error: failed to parse grammar \"%s\"\n", params.grammar.c_str());
            return 4;
        } else {
            fprintf(stderr, "%s: grammar:\n", __func__);
            grammar_parser::print_grammar(stderr, grammar);
            fprintf(stderr, "\n");
        }
    }

    // docs/cli.md publishes "rc 0 <=> every required stage succeeded", but an
    // input that could not be read only printed to stderr and `continue`d, so a
    // run in which EVERY file failed still exited 0. A caller then gets an empty
    // transcript and a success code, which is the one outcome it cannot act on.
    // Counted here and turned into a non-zero exit below.
    //
    // SCOPE: this LEGACY whisper path only. The unified dispatcher
    // (crispasr_run.cpp) already returned 20 — see its three read_audio_data
    // call sites, one of which uses the same accumulate-then-continue shape.
    // The gap was reachable through the historical default invocation,
    // `crispasr -m ggml-tiny.bin -f in.wav` with no --backend, which is exactly
    // the shape that predates the dispatcher. tests/test-input-exit-code.sh
    // pins it and deliberately omits --backend for that reason.
    int n_read_failures = 0;

    for (int f = 0; f < (int)params.fname_inp.size(); ++f) {
        const auto& fname_inp = params.fname_inp[f];
        struct fout_factory {
            std::string fname_out;
            const size_t basename_length;
            const bool is_stdout;
            bool used_stdout;
            decltype(whisper_print_segment_callback)* const print_segment_callback;
            std::ofstream fout;

            fout_factory(const std::string& fname_out_, const std::string& fname_inp, whisper_params& params)
                : fname_out{!fname_out_.empty() ? fname_out_ : fname_inp}, basename_length{fname_out.size()},
                  is_stdout{fname_out == "-"}, used_stdout{},
                  print_segment_callback{is_stdout ? nullptr : whisper_print_segment_callback} {
                if (!print_segment_callback) {
                    params.print_progress = false;
                }
            }

            bool open(const char* ext, const char* function) {
                if (is_stdout) {
                    if (used_stdout) {
                        fprintf(stderr, "warning: Not appending multiple file formats to stdout\n");
                        return false;
                    }

                    used_stdout = true;
#ifdef _WIN32
                    fout = std::ofstream{"CON"};
#else
                    fout = std::ofstream{"/dev/stdout"};
#endif
                    // Not using fprintf stderr here because it might equal stdout
                    // Also assuming /dev is mounted
                    return true;
                }

                fname_out.resize(basename_length);
                fname_out += ext;
                fout = std::ofstream{fname_out};
                if (!fout.is_open()) {
                    fprintf(stderr, "%s: failed to open '%s' for writing\n", __func__, fname_out.c_str());
                    return false;
                }
                fprintf(stderr, "%s: saving output to '%s'\n", function, fname_out.c_str());
                return true;
            }
        } fout_factory{f < (int)params.fname_out.size() ? params.fname_out[f] : "", fname_inp, params};

        std::vector<float> pcmf32;               // mono-channel F32 PCM
        std::vector<std::vector<float>> pcmf32s; // stereo-channel F32 PCM

        if (!::read_audio_data(fname_inp, pcmf32, pcmf32s, params.diarize)) {
            fprintf(stderr, "error: failed to read audio file '%s'\n", fname_inp.c_str());
            n_read_failures++;
            continue;
        }

        if (!whisper_is_multilingual(ctx)) {
            if (params.language != "en" || params.translate) {
                params.language = "en";
                params.translate = false;
                fprintf(stderr, "%s: WARNING: model is not multilingual, ignoring language and translation options\n",
                        __func__);
            }
        }
        if (params.detect_language) {
            params.language = "auto";
        }

        if (!params.no_prints) {
            // print system information
            fprintf(stderr, "\n");
            fprintf(stderr, "system_info: n_threads = %d / %d | %s\n", params.n_threads * params.n_processors,
                    std::thread::hardware_concurrency(), whisper_print_system_info());

            // print some info about the processing
            fprintf(stderr, "\n");
            fprintf(stderr,
                    "%s: processing '%s' (%d samples, %.1f sec), %d threads, %d processors, %d beams + best of %d, "
                    "lang = %s, task = %s, %stimestamps = %d ...\n",
                    __func__, fname_inp.c_str(), int(pcmf32.size()), float(pcmf32.size()) / CRISPASR_SAMPLE_RATE,
                    params.n_threads, params.n_processors, std::max(1, params.beam_size), params.best_of,
                    params.language.c_str(), params.translate ? "translate" : "transcribe",
                    params.tinydiarize ? "tdrz = 1, " : "", params.no_timestamps ? 0 : 1);

            if (params.print_colors) {
                fprintf(stderr, "%s: color scheme: red (low confidence), yellow (medium), green (high confidence)\n",
                        __func__);
            } else if (params.print_confidence) {
                fprintf(stderr,
                        "%s: confidence: highlighted (low confidence), underlined (medium), dim (high confidence)\n",
                        __func__);
            }
            fprintf(stderr, "\n");
        }

        // run the inference
        {
            whisper_full_params wparams = whisper_full_default_params(CRISPASR_SAMPLING_GREEDY);

            const bool use_grammar = (!params.grammar_parsed.rules.empty() && !params.grammar_rule.empty());
            wparams.strategy =
                (params.beam_size > 1 || use_grammar) ? CRISPASR_SAMPLING_BEAM_SEARCH : CRISPASR_SAMPLING_GREEDY;

            wparams.print_realtime = false;
            wparams.print_progress = params.print_progress;
            wparams.print_timestamps = !params.no_timestamps;
            wparams.print_special = params.print_special;
            wparams.translate = params.translate;
            wparams.language = params.language.c_str();
            wparams.detect_language = params.detect_language;
            wparams.n_threads = params.n_threads;
            wparams.n_max_text_ctx = params.max_context >= 0 ? params.max_context : wparams.n_max_text_ctx;
            wparams.offset_ms = params.offset_t_ms;
            wparams.duration_ms = params.duration_ms;

            wparams.token_timestamps = params.output_wts || params.output_jsn_full || params.max_len > 0;
            wparams.thold_pt = params.word_thold;
            wparams.max_len = params.output_wts && params.max_len == 0 ? 60 : params.max_len;
            wparams.split_on_word = params.split_on_word;
            wparams.audio_ctx = params.audio_ctx;

            wparams.debug_mode = params.debug_mode;

            wparams.tdrz_enable = params.tinydiarize; // [TDRZ]

            wparams.suppress_regex = params.suppress_regex.empty() ? nullptr : params.suppress_regex.c_str();

            wparams.initial_prompt = params.prompt.c_str();
            wparams.carry_initial_prompt = params.carry_initial_prompt;

            wparams.greedy.best_of = params.best_of;
            wparams.beam_search.beam_size = params.beam_size > 0 ? params.beam_size : 5;

            wparams.temperature_inc = params.no_fallback ? 0.0f : params.temperature_inc;
            wparams.temperature = params.temperature;

            wparams.entropy_thold = params.entropy_thold;
            wparams.logprob_thold = params.logprob_thold;
            wparams.no_speech_thold = params.no_speech_thold;

            wparams.no_timestamps = params.no_timestamps;

            wparams.suppress_nst = params.suppress_nst;

            // Resolve `--vad` without `--vad-model` to the canonical
            // ggml-silero-v6.3.0.bin in the cache, downloading on first
            // use — matches the auto-cache UX of every non-whisper
            // backend (#33). Path must outlive whisper_full(); kept on
            // this stack frame.
            // FireRedVAD (GGUF) is not compatible with whisper's internal
            // Silero-only VAD loader (#34). Detect and warn.
            const bool firered_vad = crispasr_vad_is_firered(params);
            const bool webrtc_vad = crispasr_vad_is_webrtc(params);
            const bool external_vad = firered_vad || webrtc_vad;
            const std::string resolved_vad_path = external_vad ? "" : crispasr_resolve_vad_model(params);
            wparams.vad = external_vad ? false : params.vad;
            wparams.vad_model_path = resolved_vad_path.c_str();
            if (firered_vad) {
                fprintf(stderr, "crispasr: warning: FireRedVAD is not supported in the legacy whisper path.\n"
                                "  Use --backend whisper (unified dispatch) or a non-whisper backend:\n"
                                "  crispasr --backend whisper --vad --vad-model firered-vad.gguf ...\n"
                                "  crispasr -m parakeet.gguf --vad --vad-model firered-vad.gguf ...\n");
            }

            wparams.vad_params.threshold = params.vad_threshold;
            wparams.vad_params.min_speech_duration_ms = params.vad_min_speech_duration_ms;
            wparams.vad_params.min_silence_duration_ms = params.vad_min_silence_duration_ms;
            wparams.vad_params.max_speech_duration_s = params.vad_max_speech_duration_s;
            wparams.vad_params.speech_pad_ms = params.vad_speech_pad_ms;
            wparams.vad_params.samples_overlap = params.vad_samples_overlap;

            whisper_print_user_data user_data = {&params, &pcmf32s, 0};

            const auto& grammar_parsed = params.grammar_parsed;
            auto grammar_rules = grammar_parsed.c_rules();

            if (use_grammar) {
                if (grammar_parsed.symbol_ids.find(params.grammar_rule) == grammar_parsed.symbol_ids.end()) {
                    fprintf(stderr, "%s: warning: grammar rule '%s' not found - skipping grammar sampling\n", __func__,
                            params.grammar_rule.c_str());
                } else {
                    wparams.grammar_rules = grammar_rules.data();
                    wparams.n_grammar_rules = grammar_rules.size();
                    wparams.i_start_rule = grammar_parsed.symbol_ids.at(params.grammar_rule);
                    wparams.grammar_penalty = params.grammar_penalty;
                    wparams.grammar_strict = params.grammar_strict;
                }
            }

            // this callback is called on each new segment
            // #466: methods that label after decoding print once labelled (below).
            if (!wparams.print_realtime && !params.diarize_labels_after_decode()) {
                wparams.new_segment_callback = fout_factory.print_segment_callback;
                wparams.new_segment_callback_user_data = &user_data;
            }

            if (wparams.print_progress) {
                wparams.progress_callback = whisper_print_progress_callback;
                wparams.progress_callback_user_data = &user_data;
            }

            // examples for abort mechanism
            // in examples below, we do not abort the processing, but we could if the flag is set to true

            // the callback is called before every encoder run - if it returns false, the processing is aborted
            {
                static bool is_aborted = false; // NOTE: this should be atomic to avoid data race

                wparams.encoder_begin_callback = [](struct whisper_context* /*ctx*/, struct whisper_state* /*state*/,
                                                    void* user_data) {
                    bool is_aborted = *(bool*)user_data;
                    return !is_aborted;
                };
                wparams.encoder_begin_callback_user_data = &is_aborted;
            }

            // the callback is called before every computation - if it returns true, the computation is aborted
            {
                static bool is_aborted = false; // NOTE: this should be atomic to avoid data race

                wparams.abort_callback = [](void* user_data) {
                    bool is_aborted = *(bool*)user_data;
                    return is_aborted;
                };
                wparams.abort_callback_user_data = &is_aborted;
            }

            if (whisper_full_parallel(ctx, wparams, pcmf32.data(), pcmf32.size(), params.n_processors) != 0) {
                fprintf(stderr, "%s: failed to process audio\n", argv[0]);
                return 10;
            }
        }

        // output stuff
        {
            // Collect whisper segments + tokens into the unified vector once,
            // so every writer below is whisper_context-free (except JSON,
            // which still needs ctx for systeminfo/model metadata).
            std::vector<crispasr_segment> segs = cli_whisper_collect_segments(ctx);

            // Honor --split-on-punct in the legacy whisper output path (#29).
            // Without this the writers below emit whisper's raw segments,
            // which can run 30+ seconds in CJK and ignore --split-on-punct
            // entirely. Re-segment via the unified display-segment splitter,
            // then convert back to crispasr_segment for the writers (which
            // only read t0/t1/text/speaker for non-token formats).
            if (params.split_on_punct || params.max_len > 0) {
                auto disp = crispasr_make_disp_segments(segs, params.max_len, params.split_on_punct, params.split_cjk,
                                                        params.cjk_length_split);
                std::vector<crispasr_segment> resplit;
                resplit.reserve(disp.size());
                for (auto& d : disp) {
                    crispasr_segment s;
                    s.t0 = d.t0;
                    s.t1 = d.t1;
                    s.text = std::move(d.text);
                    s.speaker = std::move(d.speaker);
                    resplit.push_back(std::move(s));
                }
                segs = std::move(resplit);
            }

            // Diarization post-step (issue #107). The whisper backend
            // came through cli.cpp's legacy main path rather than the
            // backend dispatcher in crispasr_run.cpp, so until now
            // --diarize-method only delegated to whisper.cpp's built-in
            // stereo-only energy diarize. Wire it up to the shared
            // crispasr_apply_diarize() shim so pyannote (and the other
            // methods) work here too. Only fires when the user passed
            // an explicit method — otherwise the existing whisper.cpp
            // (speaker N) string is left in place unchanged.
            if (params.diarize && !params.diarize_method.empty() && !segs.empty()) {
                CrispasrPyannoteCache pyannote_cache;
                if (params.diarize_method == "pyannote" && !pcmf32.empty()) {
                    if (!crispasr_compute_pyannote_cache(pcmf32.data(), (int)pcmf32.size(), params, pyannote_cache)) {
                        pyannote_cache = {};
                    }
                }
                const bool is_stereo =
                    pcmf32s.size() == 2 && !pcmf32s[0].empty() && pcmf32s[0].size() == pcmf32s[1].size();
                const std::vector<float>& left = is_stereo ? pcmf32s[0] : pcmf32;
                const std::vector<float>& right = is_stereo ? pcmf32s[1] : pcmf32;
                crispasr_apply_diarize(left, right, is_stereo, /*slice_t0_cs=*/0, segs, params,
                                       pyannote_cache.valid() ? &pyannote_cache : nullptr);

                // Optional embedding-based clustering (#107 P3). When
                // --diarize-embedder is set, build the pluggable
                // embedder (TitaNet today, others later) and rewrite
                // each segment's speaker label with its global cluster
                // ID. Failure to build the embedder is a warning, not
                // an error — the pyannote-local labels above survive.
                if (!params.diarize_embedder.empty() && !pcmf32.empty() && !params.diarize_embedder_is_foxnose()) {
                    auto embedder =
                        crispasr_make_speaker_embedder(params.diarize_embedder, params.n_threads, params.cache_dir);
                    if (embedder) {
                        crispasr_remap_speakers_via_embeddings(segs, pcmf32.data(), (int)pcmf32.size(), embedder.get(),
                                                               params);
                    }
                }
            }

            // #466: the live callback was held back for this method; print the
            // labelled segments now, where it would have printed them.
            if (params.diarize_labels_after_decode() && fout_factory.print_segment_callback) {
                crispasr_print_stdout(crispasr_make_disp_segments(segs, 0), !params.no_timestamps);
            }

            // macros to stringify function name
#define output_func(func, ext, param, ...)                                                                             \
    if (param && fout_factory.open(ext, #func)) {                                                                      \
        func(segs, fout_factory.fout, params, __VA_ARGS__);                                                            \
    }
#define output_ext(ext, ...) output_func(output_##ext, "." #ext, params.output_##ext, __VA_ARGS__)

            output_ext(txt, pcmf32s);
            output_ext(vtt, pcmf32s);
            output_ext(srt, pcmf32s);
            output_ext(wts, pcmf32s, fname_inp.c_str(), float(pcmf32.size() + 1000) / CRISPASR_SAMPLE_RATE,
                       fout_factory.fname_out.c_str());
            output_ext(csv, pcmf32s);
            output_func(output_json, ".json", params.output_jsn, pcmf32s, ctx);
            output_ext(lrc, pcmf32s);
            output_func(output_score, ".score.txt", params.log_score, pcmf32s);

#undef output_ext
#undef output_func

            if (fout_factory.is_stdout && !fout_factory.used_stdout) {
                fprintf(stderr, "warning: '--output-file -' used without any other '--output-*'");
            }
        }
    }

    // Post-ASR text LID: if --lid-on-transcript was set, run a text
    // classifier on the assembled transcript and emit
    // `lang=<code>\tconf=<score>` to stderr. The dispatcher peeks the
    // GGUF's general.architecture and picks fastText (GlotLID/LID-176)
    // or CLD3 automatically. Errors are logged but never fail the
    // run — the transcript output stays the source of truth.
    if (!params.lid_on_transcript.empty()) {
        std::vector<crispasr_segment> lid_segs = cli_whisper_collect_segments(ctx);
        std::string transcript;
        for (const auto& s : lid_segs) {
            if (!transcript.empty())
                transcript.push_back(' ');
            transcript += s.text;
        }
        if (transcript.empty()) {
            if (!params.no_prints)
                fprintf(stderr, "crispasr[lid-on-transcript]: empty transcript, skipping\n");
        } else {
            // Resolve `auto[:variant]` + bare-filename inputs against the
            // registry, downloading into ~/.cache/crispasr/ on first use.
            const std::string resolved =
                text_lid_resolve_path(params.lid_on_transcript, params.cache_dir, params.no_prints);
            text_lid_context* lid = resolved.empty() ? nullptr : text_lid_init_from_file(resolved.c_str(), 1);
            if (!lid) {
                fprintf(stderr, "crispasr[lid-on-transcript]: failed to load '%s'\n", params.lid_on_transcript.c_str());
            } else {
                float conf = 0.f;
                const char* lab = text_lid_predict(lid, transcript.c_str(), &conf);
                if (lab)
                    fprintf(stderr, "lang=%s\tconf=%.6f\tbackend=%s\n", lab, conf, text_lid_backend(lid));
                else
                    fprintf(stderr, "crispasr[lid-on-transcript]: prediction failed\n");
                text_lid_free(lid);
            }
        }
    }

    if (!params.no_prints) {
        whisper_print_timings(ctx);
    }
    whisper_free(ctx);

    // 4 = at least one input could not be decoded. Distinct from 10 (decoded
    // fine, inference failed) and from the 30/31/32 strict-pipeline codes.
    const int rc = n_read_failures > 0 ? 4 : 0;

#if defined(_WIN32)
    // Bypass global C++ destructors (ggml Vulkan device teardown can
    // stall indefinitely on Windows when the GPU is idle post-inference).
    // NOTE: this said _Exit(0) unconditionally, so on Windows the CLI reported
    // success no matter what happened — the exit code could not fail at all.
    std::fflush(stdout);
    std::fflush(stderr);
    _Exit(rc);
#else
    return rc;
#endif
}
