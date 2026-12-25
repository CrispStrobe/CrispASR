// crispasr_backend_dots_scribe.cpp — adapter for dots-studio/dots.scribe-mini.
//
// Joint transcription, diarization and timestamps for Mandarin and English
// meetings in one pass. The runtime is src/dots_scribe.cpp.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "whisper_params.h"

#include "dots_scribe.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

class DotsScribeBackend : public CrispasrBackend {
public:
    DotsScribeBackend() = default;
    ~DotsScribeBackend() override { DotsScribeBackend::shutdown(); }

    const char* name() const override { return "dots-scribe"; }

    uint32_t capabilities() const override {
        // CAP_INTERNAL_CHUNKING: speakers and turn times are only consistent
        // within one pass, so the dispatcher must hand over the whole clip
        // rather than 30 s slices. CAP_LANGUAGE_DETECT: the model needs no
        // language hint, so no external language ID has to run first.
        return CAP_TIMESTAMPS_NATIVE | CAP_DIARIZE | CAP_PUNCTUATION_NATIVE | CAP_LANGUAGE_DETECT |
               CAP_INTERNAL_CHUNKING;
    }

    // An explicit --chunk-seconds is the user's choice: let the dispatcher slice.
    bool honors_explicit_chunk_seconds() const override { return false; }

    bool init(const whisper_params& p) override {
        auto cp = dots_scribe_default_params();
        cp.n_threads = p.n_threads;
        cp.verbosity = p.no_prints ? 0 : 1;
        cp.use_gpu = crispasr_backend_should_use_gpu(p);
        ctx_ = dots_scribe_init_from_file(p.model.c_str(), cp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[dots-scribe]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        warn_ignored(p);
        return true;
    }

    std::vector<crispasr_segment> transcribe(const float* samples, int n_samples, int64_t t_offset_cs,
                                             const whisper_params& params) override {
        std::vector<crispasr_segment> out;
        if (!ctx_)
            return out;
        dots_scribe_set_max_new_tokens(ctx_, params.max_new_tokens_explicit ? params.max_new_tokens : 0);
        dots_scribe_result* r = dots_scribe_transcribe(ctx_, samples, n_samples);
        if (!r) {
            fprintf(stderr, "crispasr[dots-scribe]: transcription failed\n");
            return out;
        }
        out.reserve((size_t)r->n_segments);
        for (int i = 0; i < r->n_segments; i++) {
            const dots_scribe_segment& s = r->segments[i];
            crispasr_segment seg;
            seg.t0 = s.t0_cs + t_offset_cs;
            seg.t1 = s.t1_cs + t_offset_cs;
            seg.text = s.text;
            seg.speaker = "(Speaker " + std::to_string(s.speaker_id) + ") ";
            if (r->n_windows > 1)
                seg.chunk_id = s.window;
            out.push_back(std::move(seg));
        }
        dots_scribe_result_free(r);
        return out;
    }

    void shutdown() override {
        dots_scribe_free(ctx_);
        ctx_ = nullptr;
    }

private:
    // The prompt is part of the training contract, so nothing can condition it.
    static void warn_ignored(const whisper_params& p) {
        std::string ignored;
        if (!p.ask.empty())
            ignored += " --ask";
        if (!p.hotwords.empty())
            ignored += " --hotwords";
        if (!p.language.empty() && p.language != "auto" && p.language != "en" && p.language != "zh")
            ignored += " --language " + p.language;
        if (!ignored.empty() && !p.no_prints)
            fprintf(stderr, "crispasr[dots-scribe]: Mandarin and English only, with a fixed prompt; ignored:%s\n",
                    ignored.c_str());
    }

    dots_scribe_context* ctx_ = nullptr;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_dots_scribe_backend() {
    return std::unique_ptr<CrispasrBackend>(new DotsScribeBackend());
}
