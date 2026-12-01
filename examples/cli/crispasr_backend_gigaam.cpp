// crispasr_backend_gigaam.cpp — adapter for ai-sage/GigaAM-v3 (Russian ASR),
// GigaAM-v4 (Russian + English) and GigaAM-Multilingual-v2 (21 languages, with
// a language input), one runtime for all three.
//
// Wraps gigaam_init_from_file + gigaam_transcribe_ex and converts the native
// gigaam_result into std::vector<crispasr_segment>.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "whisper_params.h"

#include "gigaam.h"

#include <cstdio>
#include <cstring>

namespace {

class GigaamBackend : public CrispasrBackend {
public:
    GigaamBackend() = default;
    ~GigaamBackend() override { GigaamBackend::shutdown(); }

    const char* name() const override { return "gigaam"; }

    uint32_t capabilities() const override {
        // CAP_PUNCTUATION_NATIVE is declared for EVERY revision, for two
        // different reasons:
        //   - the `e2e_*` ones carry punctuation + casing + inverse text
        //     normalization in their SentencePiece vocabulary, so a
        //     restoration pass on top would double-punctuate (#308);
        //   - the charwise `ctc` / `rnnt` ones emit bare lowercase Cyrillic,
        //     but the auto-enabled restorer is FireRedPunc, which is trained
        //     on Chinese + English and injects FULL-WIDTH CJK punctuation into
        //     Russian ("надеждой， сладкой ... зеленый。"). Suppressing the
        //     auto pass is strictly better than that.
        // An explicit `--punc-model` still applies either way — the flag only
        // gates crispasr_should_auto_enable_punctuation().
        //
        // CAP_LANGUAGE_DETECT once a Multilingual-v2 model is loaded: its
        // `auto` hint is the model's own, so `-l auto` must reach it as is
        // rather than be resolved by whisper-tiny LID first.
        return CAP_TIMESTAMPS_NATIVE | CAP_WORD_TIMESTAMPS | CAP_TOKEN_CONFIDENCE | CAP_FLASH_ATTN |
               CAP_PUNCTUATION_NATIVE | CAP_AUTO_DOWNLOAD | (multilingual() ? CAP_LANGUAGE_DETECT : 0u);
    }

    // Russian-only, so `-l auto` should not download and run a whisper-tiny
    // LID pass to "detect" a language the model cannot change (#227).
    // GigaAM-v4 also transcribes English, but it has no language input either;
    // v4 transcribes English audio the same way under `-l auto` / `-l ru`.
    // GigaAM-Multilingual-v2 has a language input: no sole language. Before
    // init() the answer comes from the file (sole_language_for_model), so
    // `-l en` is not rejected for Multilingual-v2 and still is for v3 / v4.
    const char* sole_language() const override { return multilingual() ? nullptr : "ru"; }
    const char* sole_language_for_model(const std::string& model_path) const override {
        return gigaam_check_language_file(model_path.c_str(), "auto") >= 0 ? nullptr : "ru";
    }

    bool init(const whisper_params& p) override {
        gigaam_context_params cp = gigaam_context_default_params();
        cp.n_threads = p.n_threads;
        cp.use_flash = p.flash_attn;
        cp.verbosity = p.no_prints ? 0 : 1;
        cp.use_gpu = crispasr_backend_should_use_gpu(p);

        ctx_ = gigaam_init_from_file(p.model.c_str(), cp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[gigaam]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        if (multilingual()) {
            // Multilingual-v2: -l auto (the default), a checkpoint language,
            // or a mixture such as ru-en. Checked here, once; transcribe()
            // sets it per call because the server passes it per request.
            if (gigaam_set_language(ctx_, p.language.empty() ? "auto" : p.language.c_str()) != 0) {
                fprintf(stderr, "crispasr[gigaam]: error: unsupported language '%s' — use -l auto, one of",
                        p.language.c_str());
                for (int i = 0; i < gigaam_n_languages(ctx_); i++)
                    fprintf(stderr, " %s", gigaam_language_code(ctx_, i));
                fprintf(stderr, ", or a mixture such as ru-en\n");
                return false;
            }
            return true;
        }
        // v3 / v4 have no language input; a language flag cannot steer them.
        if (!p.language.empty() && p.language != "auto" && p.language != "ru") {
            if (gigaam_is_zapformer(ctx_))
                fprintf(stderr,
                        "crispasr[gigaam]: '%s' ignored — GigaAM-v4 transcribes Russian and English "
                        "without a language setting\n",
                        p.language.c_str());
            else
                fprintf(stderr, "crispasr[gigaam]: '%s' ignored — GigaAM-v3 is a Russian-only model\n",
                        p.language.c_str());
        }
        return true;
    }

    void warmup() override {
        if (!ctx_)
            return;
        std::vector<float> silence(8000, 0.0f);
        gigaam_result* r = gigaam_transcribe_ex(ctx_, silence.data(), (int)silence.size(), 0);
        if (r)
            gigaam_result_free(r);
    }

    std::vector<crispasr_segment> transcribe(const float* samples, int n_samples, int64_t t_offset_cs,
                                             const whisper_params& params) override {
        std::vector<crispasr_segment> out;
        if (!ctx_)
            return out;

        // The transducer's per-frame symbol cap is the only decode knob this
        // model has; forward it only when the user set --max-new-tokens
        // explicitly so the CLI's global default never shrinks it (#292).
        gigaam_set_max_symbols(ctx_, params.max_new_tokens_explicit ? params.max_new_tokens : 0);
        if (multilingual() &&
            gigaam_set_language(ctx_, params.language.empty() ? "auto" : params.language.c_str()) != 0)
            return out;

        gigaam_result* r = gigaam_transcribe_ex(ctx_, samples, n_samples, t_offset_cs);
        if (!r)
            return out;

        crispasr_segment seg;
        seg.t0 = t_offset_cs;
        seg.t1 = t_offset_cs;
        seg.text = r->text ? r->text : "";

        seg.words.reserve(r->n_words);
        for (int i = 0; i < r->n_words; i++) {
            const auto& w = r->words[i];
            crispasr_word cw;
            cw.text = w.text;
            cw.t0 = w.t0;
            cw.t1 = w.t1;
            seg.words.push_back(std::move(cw));
        }

        seg.tokens.reserve(r->n_tokens);
        for (int i = 0; i < r->n_tokens; i++) {
            const auto& t = r->tokens[i];
            crispasr_token ct;
            ct.text = t.text;
            ct.id = t.id;
            ct.t0 = t.t0;
            ct.t1 = t.t1;
            ct.confidence = t.p;
            seg.tokens.push_back(std::move(ct));
        }

        if (!seg.words.empty()) {
            seg.t0 = seg.words.front().t0;
            seg.t1 = seg.words.back().t1;
        } else if (!seg.tokens.empty()) {
            seg.t0 = seg.tokens.front().t0;
            seg.t1 = seg.tokens.back().t1;
        }

        gigaam_result_free(r);
        out.push_back(std::move(seg));
        return out;
    }

    void shutdown() override {
        if (ctx_) {
            gigaam_free(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    bool multilingual() const { return ctx_ && gigaam_n_languages(ctx_) > 0; }

    gigaam_context* ctx_ = nullptr;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_gigaam_backend() {
    return std::unique_ptr<CrispasrBackend>(new GigaamBackend());
}
