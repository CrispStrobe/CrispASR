// crispasr_backend_jais_asr.cpp — adapter for IFM/Jais-ASR (#614).
//
// Pipeline: mel → Qwen3-Omni audio encoder → LayerNorm/GELU projector →
// audio scattered into the chat-template prompt → K2-Horizon decode. ASR-only.
// The runtime strips the leading decision tag ([EG], [msa], [en], ...) and
// returns "" for the model's [IFM-NoTranscript] abstention.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "whisper_params.h"

#include "jais_asr.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

class JaisAsrBackend : public CrispasrBackend {
public:
    JaisAsrBackend() = default;
    ~JaisAsrBackend() override { JaisAsrBackend::shutdown(); }

    const char* name() const override { return "jais-asr"; }

    bool language_optional() const override { return true; }

    uint32_t capabilities() const override { return CAP_AUTO_DOWNLOAD | CAP_PUNCTUATION_NATIVE | CAP_BEAM_SEARCH; }

    bool init(const whisper_params& p) override {
        auto cp = jais_asr_context_default_params();
        cp.n_threads = p.n_threads;
        cp.verbosity = p.no_prints ? 0 : 1;
        cp.use_gpu = crispasr_backend_should_use_gpu(p);
        ctx_ = jais_asr_init_from_file(p.model.c_str(), cp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[jais-asr]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        return true;
    }

    std::vector<crispasr_segment> transcribe(const float* samples, int n_samples, int64_t t_offset_cs,
                                             const whisper_params& params) override {
        if (!ctx_)
            return {};
        if (!jais_asr_set_language(ctx_, params.language.c_str()) && !warned_lang_) {
            warned_lang_ = true;
            fprintf(stderr,
                    "crispasr[jais-asr]: language '%s' has no Jais-ASR tag (msa, en, fr, es, it or a dialect such as "
                    "EG, SA, MA); letting the model decide\n",
                    params.language.c_str());
        }
        jais_asr_set_beam_size(ctx_, params.beam_size > 0 ? params.beam_size : 1);
        jais_asr_set_max_new_tokens(ctx_, params.max_new_tokens_explicit ? params.max_new_tokens : 0);

        char* result = jais_asr_transcribe(ctx_, samples, n_samples);
        if (!result)
            return {};
        crispasr_segment seg;
        seg.text = result;
        free(result);
        seg.t0 = t_offset_cs;
        seg.t1 = t_offset_cs + (int64_t)((double)n_samples / 16000.0 * 100.0);
        return {seg};
    }

    void shutdown() override {
        if (ctx_) {
            jais_asr_free(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    jais_asr_context* ctx_ = nullptr;
    bool warned_lang_ = false;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_jais_asr_backend() {
    return std::unique_ptr<CrispasrBackend>(new JaisAsrBackend());
}
