// crispasr_backend_moss_audio.cpp — adapter for MOSS-Audio-4B-Instruct.
//
// Pipeline: mel → 32L Whisper encoder (DeepStack taps at L8/16/24) →
// audio_adapter GatedMLP → masked_scatter into prompt embeds →
// 3× deepstack merger → inject at LM L0/L1/L2 → 36L Qwen3 decode.
//
// First audio-understanding (not just ASR) backend in CrispASR —
// supports transcription, audio QA, scene description, etc via prompt.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "whisper_params.h"
#include "core/bpe.h"

#include "moss_audio.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Thin alias — delegates to core_bpe::token_bytes_to_utf8().
std::string decode_token(const std::string& s) {
    return core_bpe::token_bytes_to_utf8(s);
}

class MossAudioBackend : public CrispasrBackend {
public:
    MossAudioBackend() = default;
    ~MossAudioBackend() override { MossAudioBackend::shutdown(); }

    const char* name() const override { return "moss-audio"; }

    bool language_optional() const override { return true; }

    uint32_t capabilities() const override {
        return CAP_AUTO_DOWNLOAD | CAP_TEMPERATURE | CAP_PUNCTUATION_NATIVE | CAP_BEAM_SEARCH;
    }

    bool init(const whisper_params& p) override {
        auto cp = moss_audio_context_default_params();
        cp.n_threads = p.n_threads;
        cp.verbosity = p.no_prints ? 0 : 1;
        cp.use_gpu = crispasr_backend_should_use_gpu(p);
        ctx_ = moss_audio_init_from_file(p.model.c_str(), cp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[moss-audio]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        if (p.seed > 0)
            moss_audio_set_seed(ctx_, (uint32_t)p.seed);
        return true;
    }

    std::vector<crispasr_segment> transcribe(const float* samples, int n_samples, int64_t t_offset_cs,
                                             const whisper_params& params) override {
        if (!ctx_)
            return {};

        moss_audio_set_beam_size(ctx_, params.beam_size > 0 ? params.beam_size : 1);

        // Build transcription prompt: explicit prompt > language hint > default.
        std::string prompt_buf;
        const char* prompt = "Transcribe this audio.";
        if (!params.prompt.empty()) {
            prompt = params.prompt.c_str();
        } else if (!params.language.empty() && params.language != "auto") {
            prompt_buf = "Transcribe this audio in " + crispasr_iso_to_english_lang(params.language) + ".";
            prompt = prompt_buf.c_str();
        }

        char* result = moss_audio_process(ctx_, samples, n_samples, prompt);
        if (!result)
            return {};

        std::string text(result);
        free(result);

        // Build segment
        crispasr_segment seg;
        seg.text = text;
        seg.t0 = t_offset_cs;
        int64_t dur_cs = (int64_t)((double)n_samples / 16000.0 * 100.0);
        seg.t1 = t_offset_cs + dur_cs;
        return {seg};
    }

    void transcribe_streaming(const float* samples, int n_samples, int64_t /*t_offset_cs*/,
                              const whisper_params& params, crispasr_stream_callback on_text) override {
        if (!ctx_) {
            CrispasrBackend::transcribe_streaming(samples, n_samples, 0, params, on_text);
            return;
        }
        std::string prompt_buf_s;
        const char* prompt;
        if (!params.prompt.empty()) {
            prompt = params.prompt.c_str();
        } else if (!params.language.empty() && params.language != "auto") {
            prompt_buf_s = "Transcribe this audio in " + crispasr_iso_to_english_lang(params.language) + ".";
            prompt = prompt_buf_s.c_str();
        } else {
            prompt = "Transcribe this audio.";
        }
        std::string accumulated;
        bool first_tok = true;
        auto cb = [&](int tok_id, float /*prob*/, void* /*ud*/) {
            const char* raw = moss_audio_token_text(ctx_, tok_id);
            if (!raw)
                return;
            std::string piece = decode_token(std::string(raw));
            if (first_tok) {
                size_t sp = 0;
                while (sp < piece.size() && (piece[sp] == ' ' || piece[sp] == '\n'))
                    sp++;
                piece = piece.substr(sp);
                if (!piece.empty())
                    first_tok = false;
            }
            accumulated += piece;
            if (!accumulated.empty())
                on_text(accumulated.c_str(), false);
        };
        auto cb_fn = [](int tok_id, float prob, void* ud) { (*static_cast<decltype(cb)*>(ud))(tok_id, prob, nullptr); };
        moss_audio_process_cb(ctx_, samples, n_samples, prompt, cb_fn, &cb);
        on_text(accumulated.c_str(), true);
    }

    void shutdown() override {
        if (ctx_) {
            moss_audio_free(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    moss_audio_context* ctx_ = nullptr;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_moss_audio_backend() {
    return std::unique_ptr<CrispasrBackend>(new MossAudioBackend());
}
