// crispasr_backend_cohere_v2.cpp — CLI adapter for Cohere Transcribe 2 / Nano.
//
// -l takes one of the model's 14 languages, or "auto" / none for the model's
// own language detection (it doesn't report the language it picked).
// --transcript-mode verbatim (default, keeps fillers and repetitions) or clean.
// Decoding is greedy (--beam-size N for beam search); long audio is split
// inside the runtime below the model's 35 s clip limit. --hotwords biases
// greedy decoding toward the listed words.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "whisper_params.h"

#include "cohere_v2.h"
#include "core/asr_context_bias.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

bool wants_word_timestamps(const whisper_params& p) {
    return !p.no_timestamps || p.output_wts || p.output_jsn || p.output_jsn_full || p.output_srt || p.output_vtt ||
           p.output_lrc || p.output_csv || p.max_len > 0 || p.split_on_punct || p.diarize;
}

class CohereV2Backend : public CrispasrBackend {
public:
    CohereV2Backend() = default;
    ~CohereV2Backend() override { CohereV2Backend::shutdown(); }

    const char* name() const override { return "cohere_v2"; }

    uint32_t capabilities() const override {
        return CAP_TIMESTAMPS_NATIVE | CAP_WORD_TIMESTAMPS | CAP_LANGUAGE_DETECT | CAP_TOKEN_CONFIDENCE |
               CAP_PUNCTUATION_NATIVE | CAP_INTERNAL_CHUNKING | CAP_BEAM_SEARCH | CAP_PARALLEL_PROCESSORS |
               CAP_AUTO_DOWNLOAD;
    }

    bool init(const whisper_params& p) override {
        cohere_v2_context_params cp = cohere_v2_context_default_params();
        cp.n_threads = p.n_threads;
        cp.verbosity = p.no_prints ? 0 : 1;
        cp.use_gpu = crispasr_backend_should_use_gpu(p);
        // Word timestamps from the model's own heads: the CTC alignment refined by the word
        // boundary head (10 ms), or CRISPASR_COHERE_V2_TIMESTAMPS=ctc for the CTC head alone (80 ms).
        // Only when an output uses times: the two heads are ~12% of the encoder plus the alignment,
        // wasted on plain-text runs (-nt with txt / no file output).
        cp.word_timestamps = wants_word_timestamps(p);
        if (p.beam_size > 1)
            cp.beam_size = p.beam_size;
        const char* ts = std::getenv("CRISPASR_COHERE_V2_TIMESTAMPS");
        cp.timestamp_mode = (ts && std::string(ts) == "ctc") ? COHERE_V2_TIMESTAMPS_CTC : COHERE_V2_TIMESTAMPS_BOUNDARY;
        ctx_ = cohere_v2_init_from_file(p.model.c_str(), cp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[cohere_v2]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        apply_hotwords(p);
        if (!p.hotwords.empty() && p.beam_size > 1 && !p.no_prints)
            fprintf(stderr, "crispasr[cohere_v2]: --hotwords applies to greedy decoding; ignored with --beam-size\n");
        return true;
    }

    std::vector<crispasr_segment> transcribe(const float* samples, int n_samples, int64_t t_offset_cs,
                                             const whisper_params& params) override {
        std::vector<crispasr_segment> out;
        if (!ctx_)
            return out;
        const char* lang = (params.language.empty() || params.language == "auto") ? nullptr : params.language.c_str();
        if (lang && !cohere_v2_is_supported_language(ctx_, lang)) {
            fprintf(stderr, "crispasr[cohere_v2]: language '%s' is not supported by this model\n", lang);
            return out;
        }
        apply_hotwords(params); // per request in server mode
        cohere_v2_set_frequency_penalty(ctx_, params.frequency_penalty);
        cohere_v2_set_chunk_seconds(ctx_, params.chunk_seconds_explicit ? params.chunk_seconds : 0);
        // File and VAD dispatch already spend the processor budget on separate instances.
        const bool single_file = params.fname_inp.size() == 1 && !params.stream && !params.mic && !params.server &&
                                 !params.vad && params.vad_model.empty() && params.vad_import_file.empty();
        cohere_v2_set_batch_workers(ctx_,
                                    single_file && !crispasr_backend_should_use_gpu(params) ? params.n_processors : 1);
        const char* mode = params.transcript_mode.empty() ? nullptr : params.transcript_mode.c_str();
        cohere_v2_result* r =
            cohere_v2_transcribe_with_timestamps(ctx_, samples, n_samples, lang, mode, wants_word_timestamps(params));
        if (!r)
            return out;
        crispasr_segment seg;
        seg.t0 = t_offset_cs;
        seg.t1 = t_offset_cs + (int64_t)n_samples * 100 / 16000;
        seg.text = r->text;
        for (int i = 0; i < r->n_tokens; i++) {
            crispasr_token tok;
            tok.id = r->tokens[i];
            tok.text = cohere_v2_token_text(ctx_, tok.id);
            tok.confidence = std::exp(r->token_logprobs[i]);
            seg.tokens.push_back(std::move(tok));
        }
        for (int i = 0; i < r->n_words; i++) {
            crispasr_word w;
            w.text = r->words[i].text;
            w.t0 = t_offset_cs + (int64_t)std::lround(r->words[i].t0 * 100.0f);
            w.t1 = t_offset_cs + (int64_t)std::lround(r->words[i].t1 * 100.0f);
            seg.words.push_back(std::move(w));
        }
        if (!seg.words.empty()) {
            seg.t0 = seg.words.front().t0;
            seg.t1 = seg.words.back().t1;
        }
        if (r->align_error && !params.no_prints)
            fprintf(stderr, "crispasr[cohere_v2]: word timestamps: %s\n", r->align_error);
        out.push_back(std::move(seg));
        cohere_v2_result_free(r);
        return out;
    }

    void shutdown() override {
        if (ctx_) {
            cohere_v2_free(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    // An empty list clears the previous request's words.
    void apply_hotwords(const whisper_params& p) {
        const auto hw = core_context_bias::parse_hotwords(p.hotwords);
        std::vector<const char*> ptrs;
        for (const auto& s : hw)
            ptrs.push_back(s.c_str());
        cohere_v2_set_hotwords(ctx_, ptrs.data(), (int)ptrs.size(), p.hotwords_boost);
    }

    cohere_v2_context* ctx_ = nullptr;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_cohere_v2_backend() {
    return std::unique_ptr<CrispasrBackend>(new CohereV2Backend());
}
