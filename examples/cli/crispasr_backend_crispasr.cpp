// crispasr_backend_crispasr — CrispasrBackend wrapper around crispasr.
//
// This adapter exists so `--backend whisper` (and --list-backends) can run
// whisper through the same dispatch layer as every other crispasr backend.
// It is NOT used by the default cli.cpp whisper path: when no --backend flag
// is passed and the model is a legacy ggml-*.bin file, the historical cli.cpp
// whisper code is still entered and produces the exact byte-identical output
// it always has (including whisper-specific features like -owts karaoke,
// full-mode JSON with DTW tokens, token scoring, grammar, stereo diarize,
// whisper-internal VAD, n_processors, and so on).
//
// This wrapper deliberately exposes a REDUCED feature set — everything the
// unified `crispasr_write_*` writers already support (txt/srt/vtt/csv/lrc/
// basic JSON) plus tinydiarize speaker_turn_next. Features that the unified
// pipeline doesn't understand yet (WTS, full JSON with DTW, n_processors,
// grammar, whisper-internal VAD) require the historical path and are listed
// as CAP_* bits the wrapper does NOT advertise. `crispasr_run.cpp` then
// warns on stderr when the user requests one of those via the unified path.
//
// Capability matrix reporting (--list-backends) used to read a hardcoded
// `kWhisperCaps` constant in crispasr_backend.cpp because the wrapper didn't
// exist. With this file in place the matrix reads the capability bitmask off
// an actual instance — so there's only one source of truth.

#include "crispasr_backend.h"
#include "whisper_params.h"

#include "grammar-parser.h" // grammar_parser::parse_state::c_rules()
#include "crispasr.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

class WhisperBackend : public CrispasrBackend {
public:
    WhisperBackend() = default;
    ~WhisperBackend() override { WhisperBackend::shutdown(); }

    const char* name() const override { return "whisper"; }

    uint32_t capabilities() const override {
        // What this wrapper can actually deliver when driven by
        // crispasr_run_backend. Features exclusive to the historical
        // cli.cpp path (WTS, JSON-full with DTW, n_processors,
        // whisper-internal VAD, stereo diarize) are intentionally
        // omitted; users who need them should run without --backend on
        // a ggml-*.bin file, which keeps the byte-identical historical
        // path.
        // #308: Whisper emits cased + punctuated text natively — declare
        // CAP_PUNCTUATION_NATIVE so crispasr_should_auto_enable_punctuation does
        // NOT run FireRedPunc on top. That second pass double-capitalised the
        // first word ("Hello" -> "HEllo") and appended a spurious full stop.
        // This matches the historical no-`--backend` path, which never
        // post-punctuates whisper output.
        // Every Whisper model already handles long recordings in whisper_full's
        // native seek/window loop. Without CAP_INTERNAL_CHUNKING the unified
        // `--backend whisper` path first cut ordinary models with CrispASR's
        // generic energy chunker, so no-VAD output differed from the legacy
        // byte-identical path (#463). Tiron additionally uses its own
        // non-overlapping 30 s speaker-token windows inside that same loop.
        return CAP_TIMESTAMPS_NATIVE | CAP_WORD_TIMESTAMPS | CAP_TOKEN_CONFIDENCE | CAP_LANGUAGE_DETECT |
               CAP_TRANSLATE | CAP_TEMPERATURE | CAP_BEAM_SEARCH | CAP_GRAMMAR | CAP_FLASH_ATTN | CAP_VAD_INTERNAL |
               CAP_PARALLEL_PROCESSORS | CAP_DIARIZE | CAP_AUTO_DOWNLOAD | CAP_PUNCTUATION_NATIVE |
               CAP_INTERNAL_CHUNKING;
    }

    // #733: whisper_full uses a fixed 30 s seek loop and does not read
    // params.chunk_seconds. Keep CAP_INTERNAL_CHUNKING so default runs stay
    // byte-identical to legacy Whisper, but let explicit --chunk-seconds use
    // the dispatcher's chunker.
    bool honors_explicit_chunk_seconds() const override { return false; }

    bool init(const whisper_params& p) override {
        if (p.no_prints)
            whisper_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
        whisper_context_params cp = whisper_context_default_params();
        cp.use_gpu = p.use_gpu;
        cp.gpu_device = p.gpu_device;
        cp.flash_attn = p.flash_attn;

        ctx_ = whisper_init_from_file_with_params(p.model.c_str(), cp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[whisper]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        return true;
    }

    std::vector<crispasr_segment> transcribe(const float* samples, int n_samples, int64_t t_offset_cs,
                                             const whisper_params& p) override {
        std::vector<crispasr_segment> out;
        if (!ctx_)
            return out;

        whisper_full_params wp =
            whisper_full_default_params(p.beam_size > 1 ? CRISPASR_SAMPLING_BEAM_SEARCH : CRISPASR_SAMPLING_GREEDY);

        wp.print_realtime = false;
        wp.print_progress = false;
        wp.print_timestamps = false;
        wp.print_special = false;
        wp.translate = p.translate;
        wp.language = p.language.c_str();
        wp.detect_language = p.detect_language;
        wp.n_threads = p.n_threads;

        wp.token_timestamps = true; // needed for the word vector below
        wp.n_max_text_ctx = p.max_context >= 0 ? p.max_context : wp.n_max_text_ctx;
        wp.max_len = p.max_len;
        wp.split_on_word = p.split_on_word;
        wp.audio_ctx = p.audio_ctx;
        if (wp.audio_ctx == 0 && p.stream && n_samples > 0) {
            static const int stream_ac_gate = []() {
                const char* e = std::getenv("CRISPASR_WHISPER_STREAM_AUDIO_CTX");
                return e ? std::atoi(e) : 0;
            }();
            if (stream_ac_gate != 0) {
                if (stream_ac_gate > 1) {
                    wp.audio_ctx = std::min(1500, stream_ac_gate);
                } else {
                    const int enc_frames = (int)((n_samples + 319) / 320);
                    const int enc_ctx = std::min(1500, std::max(64, ((enc_frames + 31) / 32) * 32));
                    wp.audio_ctx = enc_ctx;
                }
            }
        }

        wp.tdrz_enable = p.tinydiarize;

        wp.initial_prompt = p.prompt.c_str();
        wp.carry_initial_prompt = p.carry_initial_prompt;

        wp.greedy.best_of = p.best_of;
        wp.beam_search.beam_size = p.beam_size;

        wp.temperature_inc = p.no_fallback ? 0.0f : p.temperature_inc;
        wp.temperature = p.temperature;

        wp.entropy_thold = p.entropy_thold;
        wp.logprob_thold = p.logprob_thold;
        wp.no_speech_thold = p.no_speech_thold;

        wp.suppress_regex = p.suppress_regex.empty() ? nullptr : p.suppress_regex.c_str();
        wp.suppress_nst = p.suppress_nst;

        wp.no_timestamps = p.no_timestamps;

        // Whisper-internal VAD. Note this is distinct from the Silero-VAD
        // slicing the crispasr dispatcher does upstream — that one produces
        // `crispasr_audio_slice` batches that we transcribe one slice at a
        // time. This is whisper's in-graph energy-based VAD that skips
        // silent regions while decoding a single call. The two compose
        // without interfering: the dispatcher's slicing is a no-op when
        // params.vad_model is empty, in which case all of whisper-internal
        // VAD's behaviour is preserved.
        // Resolve VAD model so `--vad` without `--vad-model` auto-downloads
        // CrispASR's dispatch layer (crispasr_compute_audio_slices) already
        // runs Silero / FireRed / MarbleNet / whisper-vad before calling
        // transcribe(), so the audio arriving here is pre-sliced to speech
        // segments.  Running whisper's internal VAD again is redundant and
        // doubles the VAD cost on every request — causing the performance
        // regression in #132 where VAD time accumulates 60x.
        //
        // Always disable whisper-internal VAD; the CrispASR dispatch handles
        // all VAD variants uniformly.
        wp.vad = false;
        wp.vad_model_path = "";

        // Grammar. When the user passed --grammar + --grammar-rule, the CLI
        // has already parsed the GBNF and stashed it in params.grammar_parsed.
        // Convert to whisper's C interface and hand it through. The
        // grammar_rules vector must outlive whisper_full, so it lives here
        // on the stack frame of transcribe(), not inside an if block.
        std::vector<const whisper_grammar_element*> grammar_rules;
        const bool use_grammar = (!p.grammar_parsed.rules.empty() && !p.grammar_rule.empty());
        if (use_grammar) {
            grammar_rules = p.grammar_parsed.c_rules();
            auto it = p.grammar_parsed.symbol_ids.find(p.grammar_rule);
            if (it != p.grammar_parsed.symbol_ids.end()) {
                wp.grammar_rules = grammar_rules.data();
                wp.n_grammar_rules = grammar_rules.size();
                wp.i_start_rule = it->second;
                wp.grammar_penalty = p.grammar_penalty;
                wp.grammar_strict = p.grammar_strict;
                // Beam search is required for grammar-constrained decoding.
                wp.strategy = CRISPASR_SAMPLING_BEAM_SEARCH;
            } else {
                fprintf(stderr, "crispasr[whisper]: grammar rule '%s' not found — ignoring\n", p.grammar_rule.c_str());
            }
        }

        // When the user asked for n_processors > 1, delegate parallelism
        // to whisper_full_parallel which internally clones N decoder
        // states and splits the audio into N roughly equal chunks.
        // Each chunk runs concurrently and whisper stitches the
        // segments back together. When n_processors == 1 this falls
        // through to the plain whisper_full path so the default is
        // byte-identical with the historical cli.
        const int nproc = (p.n_processors > 1) ? p.n_processors : 1;
        const int rc = (nproc > 1) ? whisper_full_parallel(ctx_, wp, samples, n_samples, nproc)
                                   : whisper_full(ctx_, wp, samples, n_samples);
        if (rc != 0) {
            fprintf(stderr, "crispasr[whisper]: %s failed\n", nproc > 1 ? "whisper_full_parallel" : "whisper_full");
            return out;
        }

        const int n_segments = whisper_full_n_segments(ctx_);
        const whisper_token eot = whisper_token_eot(ctx_);
        out.reserve(n_segments);
        for (int i = 0; i < n_segments; ++i) {
            crispasr_segment s;
            s.text = whisper_full_get_segment_text(ctx_, i);
            s.t0 = whisper_full_get_segment_t0(ctx_, i) + t_offset_cs;
            s.t1 = whisper_full_get_segment_t1(ctx_, i) + t_offset_cs;
            s.speaker_turn_next = whisper_full_get_segment_speaker_turn_next(ctx_, i);

            const int nt = whisper_full_n_tokens(ctx_, i);
            s.tokens.reserve(nt);
            for (int j = 0; j < nt; ++j) {
                const auto d = whisper_full_get_token_data(ctx_, i, j);
                if (d.id >= eot)
                    continue; // drop special tokens for display
                crispasr_token t;
                t.id = d.id;
                t.text = whisper_token_to_str(ctx_, d.id);
                t.confidence = d.p;
                t.t0 = d.t0 >= 0 ? d.t0 + t_offset_cs : -1;
                t.t1 = d.t1 >= 0 ? d.t1 + t_offset_cs : -1;
                t.t_dtw = d.t_dtw;
                t.is_special = false;
                s.tokens.push_back(std::move(t));
            }

            // Synthesize a word vector by grouping adjacent tokens on a space
            // prefix in the token text. Whisper's BPE tokens typically begin
            // a new word with a leading space.
            crispasr_word cur;
            bool have_cur = false;
            for (const auto& t : s.tokens) {
                const std::string& txt = t.text;
                const bool starts_word = !txt.empty() && txt[0] == ' ';
                if (starts_word && have_cur) {
                    s.words.push_back(std::move(cur));
                    cur = {};
                    have_cur = false;
                }
                if (!have_cur) {
                    cur.t0 = t.t0 >= 0 ? t.t0 : s.t0;
                    have_cur = true;
                }
                cur.text += txt;
                cur.t1 = t.t1 >= 0 ? t.t1 : s.t1;
            }
            if (have_cur)
                s.words.push_back(std::move(cur));

            out.push_back(std::move(s));
        }
        return out;
    }

    // ENS03: Single-window (<= 30 s) batched teacher-forced mean NLL scoring.
    // Encodes audio once, then evaluates each candidate transcript in a single
    // parallel `whisper_decode` pass and returns `-log P(y | x) / (L + 1)`.
    std::vector<double> score_hypotheses(const float* samples, int n_samples, const std::vector<std::string>& texts,
                                         const whisper_params& p) override {
        if (!ctx_ || !samples || n_samples <= 0 || texts.empty() || n_samples > 30 * 16000)
            return {};

        if (whisper_pcm_to_mel(ctx_, samples, n_samples, p.n_threads) != 0)
            return {};
        if (whisper_encode(ctx_, 0, p.n_threads) != 0)
            return {};

        const int n_vocab = whisper_n_vocab(ctx_);
        const int max_ctx = whisper_n_text_ctx(ctx_);
        if (n_vocab <= 0 || max_ctx <= 8)
            return {};

        std::vector<whisper_token> prompt;
        const whisper_token tok_sot = whisper_token_sot(ctx_);
        const whisper_token tok_eot = whisper_token_eot(ctx_);
        prompt.push_back(tok_sot);
        if (whisper_is_multilingual(ctx_)) {
            const char* lang = (!p.language.empty() && p.language != "auto") ? p.language.c_str() : "en";
            int lid = whisper_lang_id(lang);
            if (lid < 0)
                lid = whisper_lang_id("en");
            if (lid >= 0)
                prompt.push_back(tok_sot + 1 + lid);
            prompt.push_back(p.translate ? whisper_token_translate(ctx_) : whisper_token_transcribe(ctx_));
        }
        prompt.push_back(whisper_token_not(ctx_));
        const size_t n_prompt = prompt.size();

        std::vector<double> out(texts.size(), -1.0);
        for (size_t hi = 0; hi < texts.size(); ++hi) {
            const int n_needed = -whisper_tokenize(ctx_, texts[hi].c_str(), nullptr, 0);
            if (n_needed < 0)
                continue;
            const size_t max_text = (size_t)max_ctx > n_prompt + 1 ? (size_t)max_ctx - n_prompt - 1 : 0;
            if ((size_t)n_needed > max_text)
                continue;

            std::vector<whisper_token> seq = prompt;
            if (n_needed > 0) {
                seq.resize(n_prompt + (size_t)n_needed);
                const int n_tok = whisper_tokenize(ctx_, texts[hi].c_str(), seq.data() + n_prompt, n_needed);
                if (n_tok < 0)
                    continue;
                seq.resize(n_prompt + (size_t)n_tok);
            }

            if (whisper_decode(ctx_, seq.data(), (int)seq.size(), 0, p.n_threads) != 0)
                continue;
            const float* logits = whisper_get_logits(ctx_);
            if (!logits)
                continue;

            const size_t n_text = seq.size() - n_prompt;
            double sum_nll = 0.0;
            bool ok = true;
            for (size_t i = 0; i <= n_text; ++i) {
                const whisper_token target = (i < n_text) ? seq[n_prompt + i] : tok_eot;
                if (target < 0 || target >= n_vocab) {
                    ok = false;
                    break;
                }
                const float* row = logits + (n_prompt - 1 + i) * (size_t)n_vocab;
                float max_v = row[0];
                for (int v = 1; v < n_vocab; ++v) {
                    if (row[v] > max_v)
                        max_v = row[v];
                }
                double sum_exp = 0.0;
                for (int v = 0; v < n_vocab; ++v)
                    sum_exp += std::exp((double)(row[v] - max_v));
                const double log_z = (double)max_v + std::log(sum_exp);
                const double nll = -(double)row[target] + log_z;
                if (std::isnan(nll) || std::isinf(nll)) {
                    ok = false;
                    break;
                }
                sum_nll += std::max(0.0, nll);
            }
            if (ok)
                out[hi] = sum_nll / (double)(n_text + 1);
        }
        return out;
    }

    // No stereo override here — diarize is now a generic
    // dispatcher-level post-step (crispasr_diarize.cpp). The whisper
    // wrapper just transcribes mono and lets the dispatcher label
    // segments based on stereo channel energy.
    void shutdown() override {
        if (ctx_) {
            whisper_free(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    struct whisper_context* ctx_ = nullptr;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_whisper_backend() {
    return std::unique_ptr<CrispasrBackend>(new WhisperBackend());
}
