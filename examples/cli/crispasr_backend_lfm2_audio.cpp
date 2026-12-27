// crispasr_backend_lfm2_audio.cpp — adapter for LiquidAI LFM2.5-Audio.
//
// End-to-end multimodal ASR: FastConformer encoder → audio adapter →
// LFM2 hybrid conv+attention backbone → greedy text decode.
// Japanese (LFM2.5-Audio-1.5B-JP) and English (LFM2.5-Audio-1.5B).

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "whisper_params.h"

#include "lfm2_audio.h"

#include <cstdio>
#include <cstdlib> // [libc++ 23.1.3] free is no longer pulled in transitively
#include <cstring>
#include <string>
#include <vector>

namespace {

class Lfm2AudioBackend : public CrispasrBackend {
public:
    Lfm2AudioBackend() = default;
    ~Lfm2AudioBackend() override { Lfm2AudioBackend::shutdown(); }

    const char* name() const override { return "lfm2-audio"; }

    uint32_t capabilities() const override {
        return CAP_AUTO_DOWNLOAD | CAP_UNBOUNDED_INPUT | CAP_TTS | CAP_S2S | CAP_BEAM_SEARCH;
    }

    int tts_sample_rate() const override { return 24000; }

    std::vector<float> synthesize(const std::string& text, const whisper_params& params) override {
        if (!ctx_ || text.empty())
            return {};
        speech_options(params);
        if (!params.tts_voice.empty() && lfm2_audio_set_voice(ctx_, params.tts_voice.c_str()) != 0)
            fprintf(stderr,
                    "crispasr[lfm2-audio]: --voice must be us_female, us_male, uk_female or uk_male (got '%s'); using "
                    "us_female\n",
                    params.tts_voice.c_str());
        int n = 0;
        const char* lang = params.language.empty() ? nullptr : params.language.c_str();
        float* pcm = lfm2_audio_synthesize(ctx_, text.c_str(), lang, &n);
        if (!pcm || n <= 0)
            return {};
        std::vector<float> out(pcm, pcm + n);
        free(pcm);
        return out;
    }

    std::vector<float> speech_to_speech(const float* samples, int n_samples, std::string* out_text,
                                        const whisper_params& params) override {
        if (!ctx_)
            return {};
        speech_options(params);
        char* text = nullptr;
        int out_n = 0;
        const char* lang = params.language.empty() ? nullptr : params.language.c_str();
        float* pcm = lfm2_audio_speech_to_speech(ctx_, samples, n_samples, lang, &text, &out_n);
        if (text && out_text)
            *out_text = text;
        if (text)
            free(text);
        if (!pcm || out_n <= 0)
            return {};
        std::vector<float> out(pcm, pcm + out_n);
        free(pcm);
        return out;
    }

    bool init(const whisper_params& p) override {
        lfm2_audio_context_params lp = lfm2_audio_context_default_params();
        lp.n_threads = p.n_threads;
        lp.verbosity = p.no_prints ? 0 : 1;
        lp.use_gpu = crispasr_backend_should_use_gpu(p);

        ctx_ = lfm2_audio_init_from_file(p.model.c_str(), lp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[lfm2-audio]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        return true;
    }

    std::vector<crispasr_segment> transcribe(const float* samples, int n_samples, int64_t t_offset_cs,
                                             const whisper_params& params) override {
        std::vector<crispasr_segment> out;
        if (!ctx_)
            return out;

        lfm2_audio_set_beam_size(ctx_, params.beam_size > 0 ? params.beam_size : 1);
        // Forward the language hint (e.g. `-l en`) so transcribe picks the right
        // prompt prefix; nullptr keeps the model's default (Japanese).
        const char* lang = params.language.empty() ? nullptr : params.language.c_str();
        char* text = lfm2_audio_transcribe(ctx_, samples, n_samples, lang, 0);
        if (!text)
            return out;

        crispasr_segment seg;
        seg.text = text;
        seg.t0 = t_offset_cs;
        seg.t1 = t_offset_cs + (int64_t)((double)n_samples * 100.0 / 16000.0);
        free(text);

        out.push_back(std::move(seg));
        return out;
    }

    void shutdown() override {
        if (ctx_) {
            lfm2_audio_free(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    void speech_options(const whisper_params& params) {
        if (!params.tts_codec_model.empty())
            lfm2_audio_set_detokenizer_path(ctx_, params.tts_codec_model.c_str());
        lfm2_audio_set_seed(ctx_, params.seed);
    }

    lfm2_audio_context* ctx_ = nullptr;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_lfm2_audio_backend() {
    return std::make_unique<Lfm2AudioBackend>();
}
